from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv_project.dashboard import create_dashboard_app


if __name__ == "__main__":
    app = create_dashboard_app()
    app.run(host="127.0.0.1", port=8501, debug=False)
