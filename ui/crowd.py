"""Stage 1 strip for the optional crowd sentiment reading."""


def render_crowd(reading: dict) -> None:
    import plotly.graph_objects as go
    import streamlit as st

    link = ("https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr"
            "&utm_campaign=integrations&utm_content=quantsphere-terminal")
    if "message" in reading:
        st.caption(f"Crowd sentiment: {reading['message']}")
        return

    left, right = st.columns([0.25, 0.75])
    left.metric("Crowd sentiment (0-100)", f"{reading['value']:.0f}")
    left.caption(f"{reading['label']} · as of {reading['as_of']}")
    days = [day for day, _ in reading["series"]]
    values = [value for _, value in reading["series"]]
    fig = go.Figure(go.Bar(x=days, y=values, name="Sentiment Index"))
    fig.update_layout(height=140, margin=dict(l=0, r=0, t=4, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, 100])
    right.plotly_chart(fig, use_container_width=True)
    right.caption(f"Mood of public posts, last days. Not a model input, not a trading signal. "
                  f"[AssetFeed]({link})")
