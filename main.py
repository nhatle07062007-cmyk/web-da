from pathlib import Path
import uuid
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from services.charts import classification_chart_html, distribution_png
from services.csv_service import (
    compute_descriptive_stats,
    compute_summary,
    read_csv_bytes,
    render_chart_base64,
)
from services.data_service import (
    clean_scores,
    enrich_scores,
    filter_scores,
    load_scores,
    summarize,
)
from services.regression_service import predict_score

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Unified Python Web App")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

CSV_STORE: dict[str, object] = {}


def get_student_data():
    return enrich_scores(clean_scores(load_scores()))


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="home.html", context={})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/clt", response_class=HTMLResponse)
async def clt_page(request: Request):
    return templates.TemplateResponse(request=request, name="clt.html", context={})


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(request: Request, class_name: str | None = None):
    all_data = get_student_data()
    data = filter_scores(all_data, class_name)
    classes = sorted(all_data["class_name"].unique().tolist())
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "summary": summarize(data),
            "students": data.to_dict(orient="records"),
            "classes": classes,
            "selected_class": class_name or "",
            "plotly_chart": classification_chart_html(data),
        },
    )


@app.get("/api/summary")
def api_summary(class_name: str | None = None):
    data = filter_scores(get_student_data(), class_name)
    return summarize(data)


@app.get("/api/students")
def api_students(class_name: str | None = None):
    data = filter_scores(get_student_data(), class_name)
    return data.to_dict(orient="records")


@app.get("/charts/distribution.png")
def chart_distribution(class_name: str | None = None):
    data = filter_scores(get_student_data(), class_name)
    image = distribution_png(data)
    return StreamingResponse(
        image, media_type="image/png", headers={"Cache-Control": "no-store"}
    )


class PredictRequest(BaseModel):
    hours_studied: float
    attendance: float
    assignments_completed: int
    previous_score: float


@app.get("/regression", response_class=HTMLResponse)
async def regression_page(request: Request):
    return templates.TemplateResponse(request=request, name="regression.html", context={})


@app.post("/api/predict")
def api_predict(payload: PredictRequest):
    score = predict_score(
        payload.hours_studied,
        payload.attendance,
        payload.assignments_completed,
        payload.previous_score,
    )
    return {"predicted_score": score}


@app.get("/csv-stats", response_class=HTMLResponse)
async def csv_stats_page(request: Request):
    return templates.TemplateResponse(request=request, name="csv_stats.html", context={})


@app.post("/api/csv/upload")
async def api_csv_upload(
    file: UploadFile = File(...),
    separator: str = Form("auto"),
    decimal: str = Form("."),
):
    content = await file.read()
    try:
        df = read_csv_bytes(content, separator=separator, decimal=decimal)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    session_id = str(uuid.uuid4())
    CSV_STORE[session_id] = df
    numeric_cols = list(df.select_dtypes(include="number").columns)
    return {
        "session_id": session_id,
        "filename": file.filename,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "numeric_columns": [str(c) for c in numeric_cols],
        "summary": compute_summary(df),
        "preview": df.head(20).fillna("").to_dict(orient="records"),
    }


class CsvStatsRequest(BaseModel):
    session_id: str
    columns: list[str] = []


@app.post("/api/csv/stats")
def api_csv_stats(payload: CsvStatsRequest):
    df = CSV_STORE.get(payload.session_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Phiên CSV không tồn tại.")
    return {"stats": compute_descriptive_stats(df, payload.columns)}


class CsvChartRequest(BaseModel):
    session_id: str
    chart_type: str
    x_col: str
    y_col: str
    bins: int = 20


@app.post("/api/csv/chart")
def api_csv_chart(payload: CsvChartRequest):
    df = CSV_STORE.get(payload.session_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Phiên CSV không tồn tại.")
    try:
        img_b64 = render_chart_base64(
            df, payload.chart_type, payload.x_col, payload.y_col, payload.bins
        )
        return {"image_base64": img_b64}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể vẽ biểu đồ: {exc}")
