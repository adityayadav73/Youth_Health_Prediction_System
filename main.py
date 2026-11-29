from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, model_validator

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Youth Health Prediction System")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# ---------- Model load ----------
def load_model():
    """Do tarah ki files padhta hai:
    1) model/model.pkl            -> {"model": ..., "columns": [...]}
    2) train_model.joblib + train_features.joblib (alag-alag files)
    """
    pkl = BASE_DIR / "model" / "model.pkl"
    if pkl.exists():
        artifact = joblib.load(pkl)
        return artifact["model"], list(artifact["columns"])

    for folder in (BASE_DIR, BASE_DIR / "model", BASE_DIR / "Notebooks"):
        model_file = folder / "train_model.joblib"
        features_file = folder / "train_features.joblib"
        if model_file.exists() and features_file.exists():
            return joblib.load(model_file), list(joblib.load(features_file))

    return None, []


model, columns = load_model()


# ---------- Input ki jaanch ----------
class PredictIn(BaseModel):
    screen_time_hours: float = Field(ge=0, le=24)
    hours_on_short_video: float = Field(ge=0, le=24)
    sleep_hours: float = Field(ge=1, le=14)

    @model_validator(mode="after")
    def check_rules(self):
        if self.hours_on_short_video > self.screen_time_hours:
            raise ValueError("Short-video time cannot be more than total screen time.")
        if self.screen_time_hours + self.sleep_hours > 24:
            raise ValueError("Screen time and sleep together cannot be more than 24 hours.")
        return self


def get_level(score: float) -> str:
    rounded = round(score)
    if rounded <= 3:
        return "Low"
    if rounded <= 6:
        return "Medium"
    return "High"


def get_tips(data: PredictIn) -> list[str]:
    tips = []
    if data.sleep_hours < 7:
        tips.append("Try to sleep 7 to 8 hours and keep a fixed bedtime.")
    if data.screen_time_hours > 6:
        tips.append("Take a 5 minute break after every hour of screen use.")
    if data.hours_on_short_video >= 2:
        tips.append("Avoid short videos in the last hour before sleep.")
    if not tips:
        tips.append("Your routine looks balanced. Keep it up.")
    return tips


# ---------- Pages ----------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"active": "home"})


@app.get("/prediction", response_class=HTMLResponse)
def prediction_page(request: Request):
    return templates.TemplateResponse(request, "from.html", {"active": "prediction"})


@app.get("/wellness", response_class=HTMLResponse)
def wellness(request: Request):
    return templates.TemplateResponse(request, "wellness.html", {"active": "wellness"})


@app.get("/about", response_class=HTMLResponse)
def about(request: Request):
    return templates.TemplateResponse(request, "about.html", {"active": "about"})


# ---------- Prediction API ----------
@app.post("/predict")
def predict(data: PredictIn):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available. Train the model first.")

    # Form ka "short video" model ke "hours_on_TikTok" column me jaata hai
    values = {
        "screen_time_hours": data.screen_time_hours,
        "hours_on_TikTok": data.hours_on_short_video,
        "sleep_hours": data.sleep_hours,
    }
    missing = [c for c in columns if c not in values]
    if missing:
        raise HTTPException(
            status_code=500,
            detail="Model features do not match the form: " + ", ".join(missing)
                   + ". Train the model again with the 3 form features.",
        )
    row = pd.DataFrame([[values[c] for c in columns]], columns=columns)
    score = float(model.predict(row)[0])
    score = round(min(10.0, max(1.0, score)), 1)

    return {"score": score, "level": get_level(score), "tips": get_tips(data)}