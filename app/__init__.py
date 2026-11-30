from flask import Flask


def create_app():
    app = Flask(__name__)

    @app.get("/")
    def home():
        return {
            "application": "ExamPredict",
            "version": "0.1.0",
            "status": "running"
        }

    @app.get("/api/health")
    def health():
        return {"status": "healthy"}

    return app