"""Local synthetic-data Flask dashboard and REST service."""
from flask import Flask, render_template, jsonify
from werkzeug.exceptions import HTTPException
from config import load_config, artifact_dir
from api.service import RiskService
from api.routes import make_api
from audit.audit_log import AuditStore

def create_app(cfg=None, folder=None):
    cfg=cfg or load_config()
    folder=folder or artifact_dir(cfg)
    app=Flask(__name__,template_folder="templates",static_folder="static")
    app.config["MAX_CONTENT_LENGTH"]=4096
    try:
        service=RiskService(cfg,folder)
    except FileNotFoundError as e:
        raise RuntimeError("Generate data and train first: python -m data.generate_synthetic_data && python -m model.train_model") from e
    audit=AuditStore(folder/"audit.sqlite3")
    app.register_blueprint(make_api(service,audit),url_prefix="/api")
    @app.get("/")
    def index():
        return render_template("index.html")
    @app.errorhandler(HTTPException)
    def http_error(exc):
        return jsonify({"error":exc.description}),exc.code
    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["X-Frame-Options"]="DENY"
        response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        if response.mimetype=="application/json":
            response.headers["Cache-Control"]="no-store"
        return response
    return app

if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=5000,debug=False)
