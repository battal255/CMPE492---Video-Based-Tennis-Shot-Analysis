"""Local launcher for the Windows package."""
import webbrowser
from werkzeug.serving import make_server
from app import app

if __name__ == "__main__":
    server = make_server("127.0.0.1", 0, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/"
    print("TennisLens", url, flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
