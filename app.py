from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from dash import Dash, dcc, html, Input, Output, State

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW_FILE = BASE_DIR / "Speed Dating Data.csv"
CLEAN_FILE = BASE_DIR / "speed_dating_clean.csv"

TRAITS = ["attr", "sinc", "intel", "fun", "amb", "shar"]
TRAIT_LABELS = {
    "attr": "Attractive",
    "sinc": "Sincere",
    "intel": "Intelligent",
    "fun": "Fun",
    "amb": "Ambitious",
    "shar": "Shared Interests",
}

GENDER = {0: "Female", 1: "Male"}
FIELD = {
    1: "Law", 2: "Math", 3: "Social Science / Psychology",
    4: "Medical Science / Pharma / Biotech", 5: "Engineering",
    6: "English / Creative Writing / Journalism",
    7: "History / Religion / Philosophy", 8: "Business / Econ / Finance",
    9: "Education / Academia", 10: "Biology / Chemistry / Physics",
    11: "Social Work", 12: "Undergrad / Undecided",
    13: "Political Science / International Affairs", 14: "Film",
    15: "Fine Arts / Arts Administration", 16: "Languages",
    17: "Architecture", 18: "Other",
}
GOAL = {
    1: "Fun night out", 2: "Meet new people", 3: "Get a date",
    4: "Serious relationship", 5: "To say I did it", 6: "Other",
}


def run_cleaning():

    raw = pd.read_csv(RAW_FILE, encoding="latin-1")
    print(f"Step 1  Loaded raw file: {raw.shape[0]:,} rows x {raw.shape[1]} columns")

    KEEP = (
        ["iid", "pid", "gender", "age", "field_cd", "goal",
         "wave", "order", "dec", "dec_o", "match"]
        + TRAITS
        + ["prob"]
        + [f"{t}1_1" for t in TRAITS]
    )
    df = raw[KEEP].copy()
    print(f"Step 2  Kept {len(KEEP)} columns")

    df["gender_label"] = df["gender"].map(GENDER)
    df["field_label"] = df["field_cd"].map(FIELD)
    df["goal_label"] = df["goal"].map(GOAL)
    df["decision"] = df["dec"].map({1: "Yes", 0: "No"})
    print("Step 3  Added gender_label, field_label, goal_label, decision")

    for col in TRAITS + ["prob"]:
        zeros = int((df[col] == 0).sum())
        df.loc[df[col] == 0, col] = np.nan
        df[f"{col}_r"] = np.floor(df[col] + 0.5)
        print(f"Step 4  {col:5s}: set {zeros} zero rating(s) to blank, added {col}_r")

    pref_cols = [f"{t}1_1" for t in TRAITS]
    total = df[pref_cols].sum(axis=1, min_count=6)
    for t in TRAITS:
        df[f"{t}_stated"] = df[f"{t}1_1"] / total * 100
    print("Step 5  Added <trait>_stated columns (each person's six values total 100)")

    df.to_csv(CLEAN_FILE, index=False)
    print(f"Step 6  Saved {CLEAN_FILE.name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def ban_numbers(d):
    pairs = {tuple(sorted(p)) for p in zip(d["iid"], d["pid"].fillna(-1))}
    yes_by_gender = d.groupby("gender_label")["dec"].mean()
    corr = {t: d[t].corr(d["dec"]) for t in TRAITS}
    top = max(corr, key=corr.get)
    return {
        "Speed dates (unique pairs)": len(pairs),
        "Date ratings (rows)": len(d),
        "Participants": d["iid"].nunique(),
        "Yes rate": d["dec"].mean(),
        "Yes rate - women": yes_by_gender.get("Female", np.nan),
        "Yes rate - men": yes_by_gender.get("Male", np.nan),
        "Match rate": d["match"].mean(),
        "Top trait linked to a yes": TRAIT_LABELS[top],
    }


def radar_numbers(d):
    people = d.drop_duplicates("iid")

    people = people[~people["wave"].between(6, 9)]

    say = {
        t: people[f"{t}_stated"].mean()
        for t in TRAITS
    }

    corr = {
        t: d[t].corr(d["dec"])
        for t in TRAITS
    }

    corr_total = sum(corr.values())

    if (
        any(pd.isna(v) or v < 0 for v in corr.values())
        or corr_total <= 0
    ):
        do_points = [np.nan] * len(TRAITS)

    else:
        do_points = [
            corr[t] / corr_total * 100
            for t in TRAITS
        ]

    return pd.DataFrame({
        "trait": [TRAIT_LABELS[t] for t in TRAITS],
        "say_points": [say[t] for t in TRAITS],
        "do_corr": [corr[t] for t in TRAITS],
        "do_points": do_points
    })


def save_summary_numbers(df):
    groups = {
        "Everyone": df,
        "Women": df[df["gender_label"] == "Female"],
        "Men": df[df["gender_label"] == "Male"],
    }
    ban = pd.DataFrame({name: ban_numbers(g) for name, g in groups.items()})
    ban.to_csv(BASE_DIR / "ban_numbers.csv")
    print("\nBAN numbers\n", ban)

    radar = pd.concat(
        [radar_numbers(g).assign(group=name) for name, g in groups.items()],
        ignore_index=True,
    ).round(3)
    radar.to_csv(BASE_DIR / "radar_numbers.csv", index=False)
    print("\nRadar numbers\n", radar.to_string(index=False))


if CLEAN_FILE.exists():
    df = pd.read_csv(CLEAN_FILE)
elif RAW_FILE.exists():
    df = run_cleaning()
    save_summary_numbers(df)
else:
    raise FileNotFoundError(
        f"Put speed_dating_clean.csv (or Speed Dating Data.csv) in {BASE_DIR}"
    )


CREAM = "#f6ecdf"
INK = "#140c0f"
CARD = "#1d1216"
CARD_MID = "#3a2229"
BURGUNDY = "#7a1f3d"
BLUSH = "#f4c2cf"
TEXT = "#f6ecdf"
MUTED = "#c9b3b8"

YES = "#5ccf9b"
NO = "#e5566f"
WOMEN = "#f4a6bb"
MEN = "#8fb4de"
GREY_CELL = "#5f5357"

FONT_DISPLAY = "'Playfair Display', Georgia, serif"
FONT_BODY = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"

YES_SCALE = [[0.0, NO], [0.5, CARD_MID], [1.0, YES]]

MIN_DATES = 20

pio.templates["verdict"] = go.layout.Template(
    layout=go.Layout(
        font={"family": FONT_BODY, "color": TEXT, "size": 13},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[YES, NO, WOMEN, MEN],
        margin={"l": 50, "r": 20, "t": 20, "b": 50},
        xaxis={"gridcolor": CARD_MID, "zerolinecolor": CARD_MID, "linecolor": CARD_MID},
        yaxis={"gridcolor": CARD_MID, "zerolinecolor": CARD_MID, "linecolor": CARD_MID},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hoverlabel={"bgcolor": INK, "font_color": TEXT, "bordercolor": BURGUNDY},
    )
)
pio.templates.default = "verdict"

LABEL_TO_KEY = {v: k for k, v in TRAIT_LABELS.items()}
GRAPH_CONFIG = {"displayModeBar": False}


FONT = "Avenir Next, Inter, Arial, sans-serif"


def empty_figure(message="Not enough data. Try widening the age range."):
    fig = go.Figure()

    fig.add_annotation(
        text=message.replace(". ", ".<br>"),
        showarrow=False,
        font=dict(family=FONT, color=TEXT, size=14)
    )

    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        height=480
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return fig


AGE_MIN = int(df["age"].min())
AGE_MAX = int(df["age"].max())
GENDER_OPTIONS = [
    {"label": "Everyone", "value": "Everyone"},
    {"label": "Women", "value": "Female"},
    {"label": "Men", "value": "Male"},
]


def filter_rows(gender, age_range):
    lo, hi = age_range
    mask = df["age"].between(lo, hi)
    if gender in ("Female", "Male"):
        mask &= df["gender_label"].eq(gender)
    return df.loc[mask].copy()


def pct(x):
    return "-" if pd.isna(x) else f"{x:.0%}"


def caption_bars(dff):
    gaps = {t: dff.loc[dff["dec"] == 1, t].mean() - dff.loc[dff["dec"] == 0, t].mean() for t in TRAITS}
    top = sorted(gaps, key=gaps.get, reverse=True)[:3]
    a, b, c = (TRAIT_LABELS[t].lower() for t in top)
    return (f"The traits that yes and no dates are furthest apart on are {a}, {b}, and {c}. "
            "Click a trait to see how it plays out below.")


def a_or_an(n):
    return "an" if int(n) == 8 else "a"


def caption_line(dff, trait):
    name = TRAIT_LABELS[trait].lower()
    col = f"{trait}_r"
    g = dff.dropna(subset=[col]).groupby(col)["dec"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 10]
    if len(g) < 2:
        return f"Not enough dates to show how {name} ratings line up with a yes."
    lo, hi = g.iloc[0], g.iloc[-1]
    overall = dff["dec"].mean()
    return (f"Dates that get {a_or_an(hi[col])} {int(hi[col])} rating for {name} get a {hi['mean']:.0%} "
            f"yes rate, while those rated {a_or_an(lo[col])} {int(lo[col])} get {lo['mean']:.0%}. "
            f"The overall yes rate is {overall:.0%}.")


def caption_radar(dff, trait):
    rn = radar_numbers(dff)
    row = rn[rn["trait"] == TRAIT_LABELS[trait]].iloc[0]
    say, do = row["say_points"], row["do_points"]
    if pd.isna(say) or pd.isna(do):
        return "Not enough data to compare words and actions for this group."
    name = TRAIT_LABELS[trait].lower()
    if do > say + 3:
        verdict = "It matters more than people say."
    elif do < say - 3:
        verdict = "It matters less than people say."
    else:
        verdict = "It matters about as much as people say."
    return (f"People rated {name} as {say:.0f} out of 100 in importance, while its actual "
            f"contribution to a yes is {do:.0f} out of 100. {verdict}")


def caption_bonus(dff):
    d = dff.dropna(subset=["prob_r", "dec_o"])
    low, high = d[d["prob_r"] <= 3]["dec_o"], d[d["prob_r"] >= 9]["dec_o"]
    if len(low) < 20 or len(high) < 20:
        return "Not enough dates in this group to compare guesses with answers."
    return (f"People who expected a no still got a yes {low.mean():.0%} of the time, "
            f"while people who felt sure of a yes got one {high.mean():.0%} of the time.")


def make_chart1_bars(dff):

    rows = []

    for t in TRAITS:
        for dec, name in [(1, "Yes"), (0, "No")]:

            ratings = dff.loc[dff["dec"] == dec, t].dropna()

            rows.append({
                "Trait": TRAIT_LABELS[t],
                "Decision": name,
                "Average rating": ratings.mean(),
                "Responses": ratings.count()
            })

    chart_data = pd.DataFrame(rows)

    if chart_data["Responses"].sum() == 0:
        return empty_figure()

    fig = px.bar(
        chart_data,
        x="Trait",
        y="Average rating",
        color="Decision",
        barmode="group",
        color_discrete_map={"Yes": YES, "No": NO},
        category_orders={
            "Trait": [TRAIT_LABELS[t] for t in TRAITS],
            "Decision": ["Yes", "No"]
        },
        text_auto=".1f",
        hover_data={
            "Average rating": ":.2f",
            "Responses": ":,d"
        }
    )

    fig.update_traces(
        textposition="outside",
        textfont_size=12,
        cliponaxis=False
    )

    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(family=FONT, size=13, color=TEXT),
        legend_title_text="",
        legend=dict(orientation="h", y=1.04, x=0),
        margin=dict(l=55, r=15, t=45, b=65),
        clickmode="event",
        bargap=0.25,
        bargroupgap=0.06,
        height=480,
        hoverlabel=dict(
            bgcolor=INK,
            font_color=TEXT,
            bordercolor=BURGUNDY
        )
    )

    fig.update_yaxes(
        range=[0, 10],
        dtick=2,
        gridcolor=CARD_MID
    )

    fig.update_xaxes(
        title=None,
        tickangle=0,
        tickfont=dict(size=11),
        tickmode="array",
        tickvals=[TRAIT_LABELS[t] for t in TRAITS],
        ticktext=["Attractive", "Sincere", "Intelligent", "Fun", "Ambitious", "Shared<br>Interests"],
        automargin=True,
        showgrid=False
    )

    return fig


def make_chart2_heatmap(dff):

    if dff.empty:
        return empty_figure()

    scale = np.arange(1, 11)

    chemistry_data = (
        dff.groupby(["fun_r", "attr_r"])["dec"]
        .agg(["mean", "count"])
        .reset_index()
    )

    rate = chemistry_data.pivot(
        index="fun_r",
        columns="attr_r",
        values="mean"
    ).reindex(index=scale, columns=scale)

    n = chemistry_data.pivot(
        index="fun_r",
        columns="attr_r",
        values="count"
    ).reindex(index=scale, columns=scale).fillna(0)

    enough = n >= MIN_DATES

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        x=scale,
        y=scale,
        z=np.where(enough, np.nan, 1),
        customdata=n.values,
        colorscale=[[0, GREY_CELL], [1, GREY_CELL]],
        showscale=False,
        xgap=2,
        ygap=2,
        hoverongaps=False,
        hovertemplate=(
            "Attractiveness: %{x}<br>"
            "Fun: %{y}<br>"
            "Responses: %{customdata:.0f}<br>"
            "Insufficient data<extra></extra>"
        )
    ))

    heatmap_text = [
        [f"{v:.0%}" if pd.notna(v) else "" for v in row]
        for row in rate.where(enough).values
    ]

    fig.add_trace(go.Heatmap(
        x=scale,
        y=scale,
        z=rate.where(enough).values,
        customdata=n.values,
        colorscale=YES_SCALE,
        zmin=0,
        zmax=1,
        xgap=2,
        ygap=2,
        hoverongaps=False,
        text=heatmap_text,
        texttemplate="%{text}",
        textfont=dict(size=10, color=TEXT),
        colorbar=dict(
            title="Yes rate",
            tickformat=".0%"
        ),
        hovertemplate=(
            "Attractiveness: %{x}<br>"
            "Fun: %{y}<br>"
            "Yes rate: %{z:.0%}<br>"
            "Responses: %{customdata:.0f}"
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(family=FONT, size=13, color=TEXT),
        hoverlabel=dict(
            bgcolor=INK,
            font_color=TEXT,
            bordercolor=BURGUNDY
        ),
        margin=dict(l=55, r=15, t=20, b=55),
        height=480
    )

    fig.update_xaxes(
        dtick=1,
        showgrid=False
    )

    fig.update_yaxes(
        dtick=1,
        showgrid=False
    )

    return fig


def make_chart3_line(dff, trait):

    col = f"{trait}_r"

    green_flag_data = (
        dff.groupby(col)["dec"]
        .agg(["mean", "count"])
        .reset_index()
    )

    green_flag_data = green_flag_data[
        green_flag_data["count"] >= 10
    ]

    if green_flag_data.empty:
        return empty_figure()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=green_flag_data[col],
        y=green_flag_data["mean"],
        mode="lines+markers+text",
        line=dict(color=YES, width=3),
        marker=dict(
            size=9,
            color=YES,
            line=dict(color=TEXT, width=1)
        ),
        text=green_flag_data["mean"].apply(
            lambda x: f"{x:.0%}"
        ),
        textposition="top center",
        textfont=dict(size=12, color=TEXT),
        customdata=green_flag_data["count"],
        hovertemplate=(
            "Rating: %{x}/10<br>"
            "Yes rate: %{y:.1%}<br>"
            "Responses: %{customdata}"
            "<extra></extra>"
        )
    ))

    fig.add_hline(
        y=dff["dec"].mean(),
        line_dash="dot",
        line_color=NO,
        annotation_text=f"Group yes rate: {dff['dec'].mean():.0%}",
        annotation_position="bottom right",
        annotation_font_color=MUTED
    )

    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(family=FONT, size=13, color=TEXT),
        hoverlabel=dict(
            bgcolor=INK,
            font_color=TEXT,
            bordercolor=BURGUNDY
        ),
        margin=dict(l=65, r=20, t=25, b=60),
        height=480,
        showlegend=False
    )

    trait_name = TRAIT_LABELS[trait]

    if trait == "attr":
        trait_name = "Attractiveness"

    fig.update_xaxes(
        title=f"{trait_name} rating (1–10)",
        dtick=1,
        range=[0.5, 10.5],
        showgrid=False
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05],
        gridcolor=CARD_MID
    )

    return fig


def make_chart4_radar(dff, trait):

    if len(dff) < 30:
        return empty_figure()

    radar_data = radar_numbers(dff)

    if radar_data[["say_points", "do_points"]].isna().any().any():
        return empty_figure(
            "Cannot compare preferences for this group. Try widening the filters."
        )

    labels = radar_data["trait"].tolist()
    closed = labels + labels[:1]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=radar_data["say_points"].tolist()
          + radar_data["say_points"].tolist()[:1],
        theta=closed,
        mode="lines+markers",
        name="What people say",
        line=dict(color=BLUSH, width=2, dash="dash"),
        fill="toself",
        fillcolor="rgba(244,194,207,0.12)",
        hovertemplate=(
            "%{theta}<br>"
            "Stated importance: %{r:.1f} points"
            "<extra></extra>"
        )
    ))

    fig.add_trace(go.Scatterpolar(
        r=radar_data["do_points"].tolist()
          + radar_data["do_points"].tolist()[:1],
        theta=closed,
        mode="lines+markers",
        name="What links to a yes",
        line=dict(color=YES, width=3),
        fill="toself",
        fillcolor="rgba(92,207,155,0.22)",
        hovertemplate=(
            "%{theta}<br>"
            "Relative association: %{r:.1f} points"
            "<extra></extra>"
        )
    ))

    selected = TRAIT_LABELS[trait]

    selected_row = radar_data[
        radar_data["trait"] == selected
    ].iloc[0]

    fig.add_trace(go.Scatterpolar(
        r=[
            selected_row["say_points"],
            selected_row["do_points"]
        ],
        theta=[selected, selected],
        mode="markers",
        marker=dict(
            size=12,
            color=NO,
            line=dict(color=TEXT, width=2)
        ),
        name=f"Selected: {selected}",
        hovertemplate="%{theta}: %{r:.1f}<extra></extra>"
    ))

    max_value = radar_data[
        ["say_points", "do_points"]
    ].max().max()

    radial_max = max(40, np.ceil(max_value / 10) * 10)

    fig.update_layout(
        paper_bgcolor=CARD,
        font=dict(family=FONT, size=13, color=TEXT),
        polar=dict(
            bgcolor=CARD,
            radialaxis=dict(
                visible=True,
                range=[0, radial_max],
                dtick=10,
                gridcolor=CARD_MID,
                linecolor=CARD_MID
            ),
            angularaxis=dict(
                gridcolor=CARD_MID,
                linecolor=CARD_MID,
                direction="clockwise"
            )
        ),
        legend=dict(
            orientation="h",
            y=-0.12,
            font=dict(size=11),
            x=0.5,
            xanchor="center"
        ),
        hoverlabel=dict(
            bgcolor=INK,
            font_color=TEXT,
            bordercolor=BURGUNDY
        ),
        margin=dict(l=80, r=80, t=30, b=95),
        height=480
    )

    return fig


def make_bonus_signals(dff):

    signals_data = (
        dff.groupby("prob_r")["dec_o"]
        .agg(["mean", "count"])
        .reset_index()
    )

    signals_data = signals_data[
        signals_data["count"] >= 10
    ]

    if signals_data.empty:
        return empty_figure()

    fig = px.bar(
        signals_data,
        x="prob_r",
        y="mean",
        color_discrete_sequence=[YES],
        text_auto=".0%",
        hover_data={
            "prob_r": True,
            "mean": ":.1%",
            "count": ":,d"
        },
        labels={
            "prob_r": "Predicted interest (1–10)",
            "mean": "Partner actually said yes",
            "count": "Responses"
        }
    )

    fig.update_traces(
        textposition="outside",
        textfont_size=12,
        cliponaxis=False,
        marker_line_color=TEXT,
        marker_line_width=0.5
    )

    fig.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(family=FONT, size=13, color=TEXT),
        hoverlabel=dict(
            bgcolor=INK,
            font_color=TEXT,
            bordercolor=BURGUNDY
        ),
        bargap=0.30,
        margin=dict(l=65, r=20, t=25, b=65),
        height=480,
        showlegend=False
    )

    fig.update_xaxes(
        dtick=1,
        range=[0.5, 10.5],
        showgrid=False
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05],
        gridcolor=CARD_MID
    )

    return fig


CSS = f"""
:root {{
  --cream:{CREAM}; --ink:{INK}; --card:{CARD}; --mid:{CARD_MID}; --burgundy:{BURGUNDY};
  --blush:{BLUSH}; --text:{TEXT}; --muted:{MUTED};
  --yes:{YES}; --no:{NO}; --women:{WOMEN}; --men:{MEN};
  --display:{FONT_DISPLAY}; --body:{FONT_BODY};
}}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--cream); color:var(--ink); font-family:var(--body); line-height:1.5; }}
.page {{ max-width:1180px; margin:0 auto; padding:48px 24px 40px; }}

.icon {{ font-family:'Material Symbols Rounded'; font-weight:400; font-style:normal; font-size:1.15em;
  line-height:1; display:inline-block; vertical-align:-0.2em; font-variation-settings:'FILL' 1; }}

.eyebrow {{ margin:0 0 10px; font-size:13px; letter-spacing:.18em; color:var(--burgundy); font-weight:700; }}
.eyebrow .icon {{ margin-right:6px; }}
.title {{ margin:0; font-family:var(--display); font-weight:800; font-size:clamp(38px,7vw,74px); line-height:1.04; letter-spacing:-.01em; }}
.subtitle {{ margin:12px 0 0; font-family:var(--display); font-style:italic; font-size:clamp(18px,2.4vw,26px); color:var(--burgundy); }}
.header-rule {{ height:4px; width:140px; margin:28px 0 32px; border-radius:2px; background:linear-gradient(90deg,var(--burgundy),var(--blush)); }}

.bans {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:24px; }}
.ban {{ background:var(--card); color:var(--text); border:1px solid var(--burgundy); border-radius:14px; padding:18px 20px; }}
.ban-label {{ margin:0; font-size:14px; color:var(--muted); }}
.ban-label .icon {{ color:var(--blush); margin-right:6px; }}
.ban-value {{ margin:6px 0 0; font-family:var(--display); font-weight:700; font-size:clamp(30px,4vw,44px); line-height:1.1; }}
.ban-value.yes {{ color:var(--yes); }}
.ban-value.small {{ font-size:clamp(24px,3vw,32px); padding-top:8px; color:var(--blush); }}
.splitbar {{ height:6px; margin-top:12px; border-radius:3px; background:var(--no); overflow:hidden; }}
.splitbar-yes {{ height:100%; background:var(--yes); transition:width .35s ease; }}
.ban-note {{ margin:8px 0 0; font-size:12px; color:var(--muted); }}
.dot {{ display:inline-block; width:9px; height:9px; margin-right:5px; border-radius:50%; }}
.dot.women {{ background:var(--women); }}
.dot.men {{ background:var(--men); }}
.ban-split span.sep {{ margin:0 8px; opacity:.5; }}

.controls {{ display:flex; flex-wrap:wrap; gap:32px; align-items:flex-end; margin-bottom:24px; padding:18px 20px; background:var(--card); color:var(--text); border:1px solid var(--burgundy); border-radius:14px; }}
.control {{ flex:1 1 280px; }}
.control-label {{ display:block; margin-bottom:10px; font-size:14px; font-weight:600; }}
.segmented {{ display:inline-flex; border:1px solid var(--mid); border-radius:999px; overflow:hidden; }}
.segmented label {{ position:relative; display:flex; align-items:center; margin:0; padding:9px 22px; cursor:pointer; font-size:14px; color:var(--muted); border-right:1px solid var(--mid); }}
.segmented label:last-child {{ border-right:0; }}
.segmented input {{ position:absolute; inset:0; width:100%; height:100%; margin:0; opacity:0; cursor:pointer; }}
.segmented label:hover {{ color:var(--text); }}
.segmented label:has(input:focus-visible) {{ outline:2px solid var(--text); outline-offset:-2px; }}
.segmented label:has(input:checked) {{ background:var(--cream); color:var(--ink); font-weight:700; }}
.segmented label:has(input[value="Female"]:checked) {{ background:var(--women); }}
.segmented label:has(input[value="Male"]:checked) {{ background:var(--men); }}

[class*="slider-track"]:not([class*="rc-slider"]) {{ background:var(--mid) !important; }}
[class*="slider-range"]:not([class*="rc-slider"]) {{ background:var(--blush) !important; }}
[class*="slider-thumb"]:not([class*="rc-slider"]) {{ background:var(--card) !important; border:2px solid var(--blush) !important; box-shadow:none !important; }}
[class*="slider-mark"]:not([class*="rc-slider"]), [class*="slider-mark"] * {{ color:var(--muted) !important; }}
.control input[type="number"] {{ background:var(--mid) !important; color:var(--text) !important; border:1px solid var(--burgundy) !important; border-radius:6px; }}
.rc-slider-track {{ background:var(--blush) !important; }}
.rc-slider-rail {{ background:var(--mid) !important; }}
.rc-slider-handle {{ border-color:var(--blush) !important; background:var(--card) !important; opacity:1 !important; }}
.rc-slider-dot {{ border-color:var(--mid) !important; background:var(--card) !important; }}
.rc-slider-mark-text {{ color:var(--muted) !important; }}

.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; }}
.panel {{ background:var(--card); color:var(--text); border:1px solid var(--burgundy); border-radius:14px; padding:20px 20px 12px; min-width:0; }}
.panel.wide {{ grid-column:1 / -1; }}
.panel-title {{ margin:0; font-family:var(--display); font-size:25px; font-weight:700; }}
.panel-caption {{ margin:6px 0 12px; font-size:14px; color:var(--muted); max-width:64ch; }}
.bonus-tag {{ display:inline-block; margin-left:10px; padding:2px 10px; border:1px solid var(--burgundy); border-radius:999px; font-family:var(--body); font-size:12px; font-weight:500; color:var(--blush); vertical-align:middle; }}
.chart-slot {{ min-height:380px; }}

.footer {{ margin-top:32px; padding-top:16px; border-top:1px solid var(--burgundy); font-size:13px; color:var(--burgundy); }}
.footer p {{ margin:0 0 4px; }}

@media (max-width: 900px) {{
  .bans {{ grid-template-columns:repeat(2,1fr); }}
  .grid {{ grid-template-columns:1fr; }}
}}
@media (max-width: 480px) {{
  .bans {{ grid-template-columns:1fr; }}
  .page {{ padding:32px 16px; }}
}}
"""

app = Dash(__name__)
server = app.server
app.title = "The 4-Minute Verdict"

app.index_string = f"""<!DOCTYPE html>
<html lang="en">
<head>
{{%metas%}}
<title>{{%title%}}</title>
{{%favicon%}}
{{%css%}}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,700;0,800;1,500&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,1,0" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
{{%app_entry%}}
<footer>
{{%config%}}
{{%scripts%}}
{{%renderer%}}
</footer>
</body>
</html>"""


def icon(name):
    return html.Span(name, className="icon", **{"aria-hidden": "true"})


def ban_card(label, icon_name, value_id, bar_id=None, value_class="", note=None, extra=None):
    children = [
        html.P([icon(icon_name), label], className="ban-label"),
        html.P("-", id=value_id, className=f"ban-value {value_class}".strip()),
    ]
    if bar_id:
        children.append(html.Div(html.Div(id=bar_id, className="splitbar-yes", style={"width": "0%"}),
                                 className="splitbar"))
    if extra is not None:
        children.append(extra)
    if note:
        children.append(html.P(note, className="ban-note"))
    return html.Div(children, className="ban")


def panel(title, caption, graph_id, caption_id=None, wide=False, tag=None):
    title_children = [title]
    if tag:
        title_children.append(html.Span(tag, className="bonus-tag"))

    caption_props = {"className": "panel-caption"}
    if caption_id:
        caption_props["id"] = caption_id

    return html.Section([
        html.H2(title_children, className="panel-title"),
        html.P(caption, **caption_props),
        dcc.Graph(id=graph_id, config=GRAPH_CONFIG, className="chart-slot"),
    ], className="panel" + (" wide" if wide else ""))


app.layout = html.Main([
    dcc.Store(id="selected-trait", data="attr"),

    html.Header([
        html.P([icon("favorite"), "THE SCIENCE OF ATTRACTION"], className="eyebrow"),
        html.H1("The 4-Minute Verdict", className="title"),
        html.P("What actually makes someone say yes?", className="subtitle"),
        html.Div(className="header-rule"),
    ]),

    html.Div([
        ban_card("Speed dates", "favorite", "ban-dates"),
        ban_card("Second-date yes rate", "auto_awesome", "ban-yes", bar_id="ban-yes-bar",
                 value_class="yes",
                 extra=html.P([
                     html.Span(className="dot women"), html.Span("-", id="ban-yes-women"),
                     html.Span("|", className="sep"),
                     html.Span(className="dot men"), html.Span("-", id="ban-yes-men"),
                 ], className="ban-note ban-split")),
        ban_card("Mutual match rate", "auto_awesome", "ban-match", bar_id="ban-match-bar",
                 value_class="yes", note="Both people said yes"),
        ban_card("Top trait linked to a yes", "local_fire_department", "ban-trait", value_class="small"),
    ], className="bans", role="status"),

    html.Div([
        html.Div([
            html.Label("Who is rating?", className="control-label", htmlFor="gender"),
            dcc.RadioItems(
                id="gender", options=GENDER_OPTIONS, value="Everyone",
                className="segmented", labelClassName="seg-label",
            ),
        ], className="control"),
        html.Div([
            html.Label("Age range", className="control-label", htmlFor="age"),
            dcc.RangeSlider(
                id="age", min=AGE_MIN, max=AGE_MAX, step=1, value=[AGE_MIN, AGE_MAX],
                marks={a: {"label": str(a)} for a in range(20, AGE_MAX + 1, 5)},
                tooltip={"placement": "bottom", "always_visible": False},
                allowCross=False, updatemode="mouseup",
            ),
        ], className="control"),
    ], className="controls"),

    html.Div([
        panel("Looks vs. Personality", "", "chart-bars", caption_id="bars-caption"),
        panel("The Chemistry Matrix",
              "The greener the square, the more often that mix of looks and fun ratings got a yes. "
              f"Grey squares have fewer than {MIN_DATES} dates, so skip them because there isn't enough data.",
              "chart-heatmap"),
        panel("The Green Flag Effect", "", "chart-line", caption_id="line-caption"),
        panel("Say vs. Do", "", "chart-radar", caption_id="radar-caption"),
        panel("Can You Read Romantic Signals?", "", "chart-bonus",
              caption_id="bonus-caption", wide=True, tag="Bonus"),
    ], className="grid"),

    html.Footer([
        html.P("Data: Fisman & Iyengar, Columbia University (2002–2004), via Kaggle."),
        html.P("These charts show associations, not proof of cause."),
    ], className="footer"),
], className="page")


@app.callback(
    Output("selected-trait", "data"),
    Input("chart-bars", "clickData"),
    State("selected-trait", "data"),
    prevent_initial_call=True,
)
def pick_trait(click_data, current):
    if not click_data:
        return current
    label = click_data["points"][0].get("x")
    return LABEL_TO_KEY.get(label, current)


@app.callback(
    Output("ban-dates", "children"),
    Output("ban-yes", "children"),
    Output("ban-yes-bar", "style"),
    Output("ban-yes-women", "children"),
    Output("ban-yes-men", "children"),
    Output("ban-match", "children"),
    Output("ban-match-bar", "style"),
    Output("ban-trait", "children"),
    Output("chart-bars", "figure"),
    Output("chart-heatmap", "figure"),
    Output("chart-bonus", "figure"),
    Output("bars-caption", "children"),
    Output("bonus-caption", "children"),
    Input("gender", "value"),
    Input("age", "value"),
)
def update_overview(gender, age_range):
    dff = filter_rows(gender, age_range)
    if len(dff) < 30:
        blank = {"width": "0%"}
        msg = "No dates match these filters. Widen the age range."
        return ("-", "-", blank, "-", "-", "-", blank, "-",
                empty_figure(), empty_figure(), empty_figure(), msg, msg)

    b = ban_numbers(dff)
    return (
        f"{b['Speed dates (unique pairs)']:,}",
        f"{b['Yes rate']:.0%}", {"width": f"{b['Yes rate'] * 100:.1f}%"},
        f"Women {pct(b['Yes rate - women'])}",
        f"Men {pct(b['Yes rate - men'])}",
        f"{b['Match rate']:.0%}", {"width": f"{b['Match rate'] * 100:.1f}%"},
        b["Top trait linked to a yes"],
        make_chart1_bars(dff),
        make_chart2_heatmap(dff),
        make_bonus_signals(dff),
        caption_bars(dff),
        caption_bonus(dff),
    )


@app.callback(
    Output("chart-line", "figure"),
    Output("chart-radar", "figure"),
    Output("line-caption", "children"),
    Output("radar-caption", "children"),
    Input("gender", "value"),
    Input("age", "value"),
    Input("selected-trait", "data"),
)
def update_trait_charts(gender, age_range, trait):
    dff = filter_rows(gender, age_range)
    if len(dff) < 30:
        msg = "No dates match these filters. Widen the age range."
        return empty_figure(), empty_figure(), msg, msg
    return (make_chart3_line(dff, trait), make_chart4_radar(dff, trait),
            caption_line(dff, trait), caption_radar(dff, trait))


if __name__ == "__main__":
    app.run(debug=False, port=8050)