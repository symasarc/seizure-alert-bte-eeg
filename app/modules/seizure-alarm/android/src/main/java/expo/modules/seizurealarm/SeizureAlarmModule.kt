package expo.modules.seizurealarm

import android.app.Notification
import android.app.NotificationManager
import android.app.Activity
import android.app.Application
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class SeizureAlarmModule : Module() {
  private var player: MediaPlayer? = null
  private var alarmWindow = false
  private var savedVolume: Int? = null

  private val lifecycle = object : Application.ActivityLifecycleCallbacks {
    override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) = applyWindow(activity)
    override fun onActivityResumed(activity: Activity) = applyWindow(activity)
    override fun onActivityStarted(activity: Activity) {}
    override fun onActivityPaused(activity: Activity) {}
    override fun onActivityStopped(activity: Activity) {}
    override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) {}
    override fun onActivityDestroyed(activity: Activity) {}
  }

  private fun applyWindow(activity: Activity) {
    activity.runOnUiThread {
      activity.setShowWhenLocked(alarmWindow)
      activity.setTurnScreenOn(alarmWindow)
    }
  }

  private fun stopRing() {
    player?.let {
      try {
        it.stop()
      } catch (_: Exception) {}
      it.release()
    }
    player = null
  }

  private fun raiseVolume() {
    try {
      val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
      if (savedVolume == null) savedVolume = am.getStreamVolume(AudioManager.STREAM_ALARM)
      am.setStreamVolume(AudioManager.STREAM_ALARM, am.getStreamMaxVolume(AudioManager.STREAM_ALARM), 0)
    } catch (_: SecurityException) {
    } catch (_: IllegalStateException) {
    }
  }

  private fun restoreVolume() {
    val saved = savedVolume ?: return
    savedVolume = null
    try {
      val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
      am.setStreamVolume(AudioManager.STREAM_ALARM, saved, 0)
    } catch (_: SecurityException) {
    } catch (_: IllegalStateException) {
    }
  }

  private val context: Context
    get() = appContext.reactContext ?: throw IllegalStateException("React context lost")

  private fun launch(intent: Intent) {
    intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    context.startActivity(intent)
  }

  private fun packageUri() = Uri.parse("package:${context.packageName}")

  private fun openAppDetails() =
    launch(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, packageUri()))

  private fun canFullScreen(): Boolean {
    if (Build.VERSION.SDK_INT < 34) return true
    val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
    return nm.canUseFullScreenIntent()
  }

  private fun accentColor(): Int {
    val id = context.resources.getIdentifier("notification_icon_color", "color", context.packageName)
    return if (id != 0) ContextCompat.getColor(context, id) else Color.RED
  }

  override fun definition() = ModuleDefinition {
    Name("SeizureAlarm")

    Function("post") { tag: String, channelId: String, title: String, body: String, insistent: Boolean, silent: Boolean ->
      val ctx = context
      val nm = NotificationManagerCompat.from(ctx)
      if (!nm.areNotificationsEnabled()) return@Function false
      val intent = ctx.packageManager.getLaunchIntentForPackage(ctx.packageName)
        ?: return@Function false
      intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
      val pi = PendingIntent.getActivity(
        ctx, tag.hashCode(), intent, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
      )
      val icon = ctx.resources.getIdentifier("notification_icon", "drawable", ctx.packageName)
      if (silent) nm.cancel(tag, 0)
      val builder = NotificationCompat.Builder(ctx, channelId)
        .setSmallIcon(if (icon != 0) icon else ctx.applicationInfo.icon)
        .setColor(accentColor())
        .setContentTitle(title)
        .setContentText(body)
        .setCategory(NotificationCompat.CATEGORY_ALARM)
        .setPriority(NotificationCompat.PRIORITY_MAX)
        .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
        .setOngoing(true)
        .setAutoCancel(false)
        .setContentIntent(pi)
        .setSilent(silent)
        .setOnlyAlertOnce(silent)
        .setFullScreenIntent(pi, true)
      val n = builder.build()
      if (insistent && !silent) n.flags = n.flags or Notification.FLAG_INSISTENT
      try {
        nm.notify(tag, 0, n)
        true
      } catch (e: SecurityException) {
        false
      }
    }

    Function("startRing") {
      stopRing()
      val ctx = context
      val id = ctx.resources.getIdentifier("alarm", "raw", ctx.packageName)
      if (id == 0) return@Function false
      try {
        val mp = MediaPlayer()
        mp.setAudioAttributes(
          AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_ALARM)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
        )
        ctx.resources.openRawResourceFd(id).use { mp.setDataSource(it.fileDescriptor, it.startOffset, it.length) }
        mp.isLooping = true
        mp.prepare()
        mp.start()
        player = mp
        true
      } catch (e: Exception) {
        stopRing()
        false
      }
    }

    Function("stopRing") { stopRing() }

    Function("raiseAlarmVolume") { raiseVolume() }

    Function("restoreAlarmVolume") { restoreVolume() }

    Function("isInteractive") {
      (context.getSystemService(Context.POWER_SERVICE) as PowerManager).isInteractive
    }

    Function("setAlarmWindow") { on: Boolean ->
      alarmWindow = on
      appContext.currentActivity?.let { applyWindow(it) }
    }

    Function("wakeScreen") {
      val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
      @Suppress("DEPRECATION")
      val lock = pm.newWakeLock(
        PowerManager.SCREEN_BRIGHT_WAKE_LOCK or PowerManager.ACQUIRE_CAUSES_WAKEUP,
        "seizurealarm:wake"
      )
      lock.acquire(5000)
    }

    OnCreate {
      (appContext.reactContext?.applicationContext as? Application)?.registerActivityLifecycleCallbacks(lifecycle)
    }

    OnDestroy {
      (appContext.reactContext?.applicationContext as? Application)?.unregisterActivityLifecycleCallbacks(lifecycle)
      stopRing()
      restoreVolume()
    }

    Function("cancel") { tag: String ->
      NotificationManagerCompat.from(context).cancel(tag, 0)
    }

    Function("canUseFullScreenIntent") { canFullScreen() }

    Function("openFullScreenIntentSettings") {
      if (Build.VERSION.SDK_INT >= 34) {
        launch(Intent(Settings.ACTION_MANAGE_APP_USE_FULL_SCREEN_INTENT, packageUri()))
      } else {
        openAppDetails()
      }
    }

    Function("isIgnoringBatteryOptimizations") {
      val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
      pm.isIgnoringBatteryOptimizations(context.packageName)
    }

    Function("requestIgnoreBatteryOptimizations") {
      try {
        launch(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, packageUri()))
      } catch (e: Exception) {
        launch(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
      }
    }

    Function("openAppSettings") { openAppDetails() }
  }
}
