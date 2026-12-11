import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, r2_score
from tqdm import tqdm

WORKERS = 5
DEFAULT_SIZE = 200


def post_process(value):
    if isinstance(value, str):
        value = value.replace("$", "").replace(",", "")
        match = re.search(r"[-+]?\d*\.\d+|\d+", value)
        return float(match.group()) if match else 0.0
    return float(value)


def color_for(error, truth):
    if error < 40 or error / truth < 0.2:
        return "green"
    if error < 80 or error / truth < 0.4:
        return "orange"
    return "red"


def error_trend(df, title):
    x = np.arange(1, len(df) + 1)
    mean = df.error.expanding().mean().to_numpy()
    ci = 1.96 * df.error.expanding().std().fillna(0).to_numpy() / np.sqrt(x)
    fig = go.Figure([
        go.Scatter(x=x, y=mean + ci, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False),
        go.Scatter(x=x, y=mean - ci, mode="lines", line=dict(width=0), fill="tonexty",
                   fillcolor="rgba(128,128,128,0.2)", hoverinfo="skip", showlegend=False),
        go.Scatter(x=x, y=mean, mode="lines", line=dict(width=3, color="firebrick")),
    ])
    fig.update_layout(
        title=f"{title} average error ${mean[-1]:,.2f} ± ${ci[-1]:,.2f}",
        xaxis_title="Datapoints",
        yaxis_title="Average absolute error ($)",
        width=1000, height=360, template="plotly_white", showlegend=False,
    )
    fig.show()


def scatter(df, summary):
    fig = px.scatter(
        df, x="truth", y="guess", color="color",
        color_discrete_map={"green": "green", "orange": "orange", "red": "red"},
        hover_name="title",
        labels={"truth": "Actual price", "guess": "Predicted price"},
        title=summary, width=1000, height=800,
    )
    top = float(max(df.truth.max(), df.guess.max()))
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines",
                             line=dict(dash="dash", color="deepskyblue"), showlegend=False))
    fig.update_xaxes(range=[0, top])
    fig.update_yaxes(range=[0, top])
    fig.update_layout(showlegend=False)
    fig.show()


def evaluate(predictor, data, size=DEFAULT_SIZE, workers=WORKERS, title=None):
    title = title or predictor.__name__.replace("_", " ").title()
    sample = data[:size]

    def run_one(item):
        guess = post_process(predictor(item))
        error = abs(guess - item.price)
        return {
            "title": item.title[:40],
            "truth": item.price,
            "guess": guess,
            "error": error,
            "color": color_for(error, item.price),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(tqdm(pool.map(run_one, sample), total=len(sample)))
    df = pd.DataFrame(rows)

    average = df.error.mean()
    mse = mean_squared_error(df.truth, df.guess)
    r2 = r2_score(df.truth, df.guess) * 100
    summary = f"{title}<br><b>Error:</b> ${average:,.2f} <b>MSE:</b> {mse:,.0f} <b>r2:</b> {r2:.1f}%"
    print(f"{title}: error ${average:,.2f}, MSE {mse:,.0f}, r2 {r2:.1f}%")

    error_trend(df, title)
    scatter(df, summary)
    return df
