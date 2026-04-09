import json
import math
import time
from gi.repository import GLib
from bluezero import adapter, peripheral, device

SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
RX_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

class Sender:
    tx_char = None
    t0 = time.time()

    @classmethod
    def on_connect(cls, dev: device.Device):
        print("Connected:", dev.address)

    @classmethod
    def on_disconnect(cls, adapter_addr, device_addr):
        print("Disconnected:", device_addr)
        cls.tx_char = None

    @classmethod
    def on_notify(cls, notifying, characteristic):
        print("Notify enabled:", notifying)
        cls.tx_char = characteristic if notifying else None

    @classmethod
    def on_rx_write(cls, value, options):
        try:
            text = bytes(value).decode("utf-8", errors="ignore")
            print("PC -> Pi:", text)
        except Exception:
            print("PC -> Pi raw:", value)

    @classmethod
    def send_packet(cls):
        if cls.tx_char is None:
            return True

        t = time.time() - cls.t0
        payload = {
            "x": int(240 + 100 * math.cos(t)),
            "y": int(160 + 80 * math.sin(t)),
            "click": int((int(t) // 2) % 2),
            "ts_ms": int(time.time() * 1000),
        }
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        characteristic = cls.tx_char
        # Bluezero 0.8.0 这里通常用 set_value + notify
        characteristic.set_value(list(raw))
        try:
            characteristic.notify_value(list(raw))
        except Exception:
            pass
        return True

def main():
    adapters = list(adapter.Adapter.available())
    if not adapters:
        raise RuntimeError("No BLE adapter found")

    adapter_addr = adapters[0].address
    ble = peripheral.Peripheral(adapter_addr, local_name="Pi-Hand-Controller")

    ble.add_service(srv_id=1, uuid=SERVICE_UUID, primary=True)

    ble.add_characteristic(
        srv_id=1,
        chr_id=1,
        uuid=RX_UUID,
        value=[],
        notifying=False,
        flags=["write", "write-without-response"],
        write_callback=Sender.on_rx_write,
        read_callback=None,
        notify_callback=None,
    )

    ble.add_characteristic(
        srv_id=1,
        chr_id=2,
        uuid=TX_UUID,
        value=[],
        notifying=False,
        flags=["notify"],
        write_callback=None,
        read_callback=None,
        notify_callback=Sender.on_notify,
    )

    ble.on_connect = Sender.on_connect
    ble.on_disconnect = Sender.on_disconnect

    GLib.timeout_add(100, Sender.send_packet)   # 10Hz
    print("Advertising as Pi-Hand-Controller")
    ble.publish()

if __name__ == "__main__":
    main()