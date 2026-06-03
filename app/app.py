import base64
import os
import time
from io import BytesIO
from pathlib import Path

import matplotlib
import pandas as pd
import redis
from dotenv import load_dotenv
from flask import Flask, render_template

matplotlib.use("Agg")
import matplotlib.pyplot as plt

load_dotenv()

cache = redis.Redis(
    host=os.getenv("REDIS_HOST", "redis"),
    port=6379,
    password=os.getenv("REDIS_PASSWORD", ""),
)
app = Flask(__name__)
DATASET_PATH = Path(__file__).resolve().parent / "data" / "titanic.csv"


def get_hit_count():
    retries = 5
    while True:
        try:
            return cache.incr("hits")
        except redis.exceptions.ConnectionError as exc:
            if retries == 0:
                raise exc
            retries -= 1
            time.sleep(0.5)


def build_survivor_chart(df: pd.DataFrame) -> str:
    survivors = (
        df[df["survived"] == 1]
        .groupby("sex", as_index=True)["survived"]
        .count()
        .reindex(["female", "male"], fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(survivors.index, survivors.values, color=["#e91e63", "#1e88e5"])
    ax.set_title("Titanic survivors by sex")
    ax.set_xlabel("Sex")
    ax.set_ylabel("Survivors")
    ax.bar_label(bars)
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/")
def hello():
    count = get_hit_count()
    return render_template("hello.html", name="BIPM", count=count)


@app.route("/titanic")
def titanic():
    titanic_df = pd.read_csv(DATASET_PATH)
    table_html = titanic_df.head(5).to_html(index=False, classes="striped")
    chart_base64 = build_survivor_chart(titanic_df)
    return render_template("titanic.html", table=table_html, chart=chart_base64)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80, debug=True)
