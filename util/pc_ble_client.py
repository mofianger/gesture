import asyncio
import json
from bleak import BleakScanner, BleakClient

DEVICE_NAME = "Pi-Hand-Controller"
TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

buffer = ""

def handle_notify(_, data: bytearray):
    global buffer
    buffer += bytes(data).decode("utf-8", errors="ignore")

    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            print("RX:", obj)
        except Exception as e:
            print("Bad packet:", line, e)

async def main():
    print("Scanning...")
    devices = await BleakScanner.discover(timeout=5.0)

    target = None
    for d in devices:
        print("Found:", d.name, d.address)
        if d.name == DEVICE_NAME:
            target = d

    if target is None:
        raise RuntimeError(f"Device not found: {DEVICE_NAME}")

    print("Connecting:", target.name, target.address)

    async with BleakClient(target) as client:
        print("Connected:", client.is_connected)

        await client.start_notify(TX_UUID, handle_notify)
        print("Subscribed. Waiting for notifications...")

        while True:
            await asyncio.sleep(1)

if __name__ == "__main__":
    asyncio.run(main())