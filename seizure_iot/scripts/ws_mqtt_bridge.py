"""WebSocket -> TCP MQTT bridge. Run: python scripts/ws_mqtt_bridge.py [--listen-port 9001 --mqtt-port 1883]
Needs: pip install websockets. Authentication and ACLs stay in the broker."""
import argparse
import asyncio
import time

import websockets

SUBPROTOCOLS = ["mqtt", "mqttv3.1"]


async def handle(ws, mqtt_host, mqtt_port):
    peer = ws.remote_address
    try:
        reader, writer = await asyncio.open_connection(mqtt_host, mqtt_port)
    except OSError as e:
        print(f"{time.strftime('%H:%M:%S')} {peer} broker unreachable: {e}", flush=True)
        await ws.close(1011)
        return
    print(f"{time.strftime('%H:%M:%S')} connect {peer}", flush=True)

    async def ws_to_tcp():
        async for data in ws:
            writer.write(data if isinstance(data, bytes) else data.encode())
            await writer.drain()

    async def tcp_to_ws():
        while data := await reader.read(65536):
            await ws.send(data)

    tasks = [asyncio.create_task(ws_to_tcp()), asyncio.create_task(tcp_to_ws())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        writer.close()
        await ws.close()
        print(f"{time.strftime('%H:%M:%S')} disconnect {peer}", flush=True)


async def main(a):
    async def h(ws):
        await handle(ws, a.mqtt_host, a.mqtt_port)

    async with websockets.serve(h, a.listen_host, a.listen_port, subprotocols=SUBPROTOCOLS,
                                ping_interval=None, max_size=None):
        print(f"bridge ws://{a.listen_host}:{a.listen_port} -> tcp://{a.mqtt_host}:{a.mqtt_port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--listen-host", default="0.0.0.0")
    p.add_argument("--listen-port", type=int, default=9001)
    p.add_argument("--mqtt-host", default="127.0.0.1")
    p.add_argument("--mqtt-port", type=int, default=1883)
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        pass
