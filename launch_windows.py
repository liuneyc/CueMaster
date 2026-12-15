"""Start the local Windows demo or reopen an existing instance."""

from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import socket
import sys

HOST = "127.0.0.1"
PORTS = (8000, 8001)
STOP = Path(".cache/windows-demo.stop")


def running(port):
    connection = HTTPConnection(HOST, port, timeout=2)
    try:
        connection.request("GET", "/api/table")
        response = connection.getresponse()
        if response.status != 200:
            return False
        table = json.loads(response.read(65536))
        return (isinstance(table, dict) and table.get("defaultPreset") == "break"
                and len(table.get("pockets", ())) == 6 and "lesson" in table.get("presets", {}))
    except (OSError, HTTPException, ValueError, TypeError):
        return False
    finally:
        connection.close()


def open_table(port):
    url = f"http://{HOST}:{port}/"
    print(f"CueMaster  {url}", flush=True)
    try:
        os.startfile(url)
    except OSError:
        print("请在浏览器中打开上方网址。")


def main():
    os.chdir(Path(__file__).resolve().parent)
    STOP.parent.mkdir(exist_ok=True)
    if not Path("dist/index.html").is_file() or not any(Path("dist/assets").glob("*.js")):
        sys.exit("网页文件缺失，请先执行 npm run build。")

    for port in PORTS:
        if running(port):
            open_table(port)
            return

    print("正在启动九球训练台，请保留本窗口。按 Ctrl+C 停止服务。", flush=True)
    import uvicorn
    from backend.app import app

    class DemoServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                open_table(self.config.port)

        async def on_tick(self, counter):
            if counter % 10 == 0 and STOP.exists():
                STOP.unlink(missing_ok=True)
                return True
            return await super().on_tick(counter)

    for port in PORTS:
        with socket.socket() as listener:
            try:
                listener.bind((HOST, port))
            except OSError as error:
                print(f"端口 {port} 不可用，{error}")
                continue
            STOP.unlink(missing_ok=True)
            server = DemoServer(uvicorn.Config(app, host=HOST, port=port))
            try:
                server.run(sockets=[listener])
            except KeyboardInterrupt:
                return
            if not server.started:
                sys.exit("服务启动失败，请检查上方错误。")
            return
    sys.exit("端口 8000 和 8001 均不可用，请释放其中一个端口后重试。")


if __name__ == "__main__":
    main()
