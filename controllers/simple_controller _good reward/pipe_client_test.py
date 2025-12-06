import win32file, pywintypes, time

PIPE = r"\\.\pipe\webots_state1"

print("[CLIENT] Waiting to connect...")
while True:
    try:
        h = win32file.CreateFile(
            PIPE,
            win32file.GENERIC_WRITE,
            0, None,
            win32file.OPEN_EXISTING,
            0, None
        )
        break
    except pywintypes.error:
        time.sleep(0.2)

print("[CLIENT] Connected!")

for i in range(5):
    msg = f"hello {i}\n".encode()
    win32file.WriteFile(h, msg)
    print("[CLIENT] sent hello", i)
    time.sleep(1)
