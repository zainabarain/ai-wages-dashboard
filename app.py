import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import dash
from dash import dcc, html, Input, Output, dash_table
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("merged_data.csv")
FEATURES = ["AIOE", "LLM_BETA", "LLM_GAMMA", "LOG_EMP"]
TARGET   = "LOG_WAGE"
X = df[FEATURES].values
y = df[TARGET].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

models = {
    "Linear Regression": LinearRegression().fit(X_train, y_train),
    "CART":              DecisionTreeRegressor(max_depth=3, random_state=42).fit(X_train, y_train),
    "Random Forest":     RandomForestRegressor(n_estimators=400, random_state=42).fit(X_train, y_train),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=42).fit(X_train, y_train),
}

model_results = {}
for name, m in models.items():
    yp = m.predict(X_test)
    model_results[name] = {
        "Train R2":  round(r2_score(y_train, m.predict(X_train)), 3),
        "Test R2":   round(r2_score(y_test, yp), 3),
        "Test RMSE": round(np.sqrt(mean_squared_error(y_test, yp)), 3),
        "Test MAE":  round(mean_absolute_error(y_test, yp), 3),
        "predictions": yp,
        "model": m,
    }

rf_importances = pd.Series(models["Random Forest"].feature_importances_, index=FEATURES).sort_values()
Xc = np.column_stack([np.ones(len(X_train)), X_train])
coeffs = np.linalg.lstsq(Xc, y_train, rcond=None)[0]
coef_df = pd.DataFrame({"Feature": ["Intercept"] + FEATURES, "Coefficient": np.round(coeffs, 4)})

med_aioe = df["AIOE"].median()
med_wage = df["A_MEAN"].median()

def get_quadrant(row):
    hi_ai  = row["AIOE"]  >= med_aioe
    hi_pay = row["A_MEAN"] >= med_wage
    if hi_ai  and hi_pay:      return "High AI / High Pay"
    if hi_ai  and not hi_pay:  return "High AI / Low Pay"
    if not hi_ai and hi_pay:   return "Low AI / High Pay"
    return "Low AI / Low Pay"

df["Quadrant"] = df.apply(get_quadrant, axis=1)

QUAD_COLORS = {
    "High AI / High Pay": "#1f4e79",
    "High AI / Low Pay":  "#c0504d",
    "Low AI / High Pay":  "#2e7d32",
    "Low AI / Low Pay":   "#e8a33d",
}
MODEL_COLORS = {
    "Linear Regression": "#1f4e79",
    "CART":              "#c0504d",
    "Random Forest":     "#2e7d32",
    "Gradient Boosting": "#e8a33d",
}

CARD = {"background":"#fff","borderRadius":"10px","padding":"20px","marginBottom":"20px","boxShadow":"0 2px 8px rgba(0,0,0,0.08)"}
HEADER_STYLE = {"background":"#1f4e79","color":"white","padding":"28px 40px","marginBottom":"28px"}

def metric_card(label, value, color):
    return html.Div(style={"background":color,"color":"white","borderRadius":"8px","padding":"14px 18px",
                            "minWidth":"110px","textAlign":"center","display":"inline-block","margin":"5px"}, children=[
        html.Div(str(value), style={"fontSize":"1.5rem","fontWeight":"bold"}),
        html.Div(label, style={"fontSize":"0.78rem","marginTop":"3px","opacity":0.9}),
    ])

def layout_explore():
    hist_fig = px.histogram(df, x=df["A_MEAN"]/1000, nbins=45,
        labels={"x":"Mean Annual Wage ($k)","y":"Occupations"}, color_discrete_sequence=["#1f4e79"])
    hist_fig.update_layout(bargap=0.05, plot_bgcolor="white", paper_bgcolor="white")

    scat_fig = px.scatter(df, x="AIOE", y=df["A_MEAN"]/1000, color="LLM_BETA",
        hover_name="OCC_TITLE", hover_data={"AIOE":":.3f","LLM_BETA":":.3f","A_MEAN":":,.0f"},
        labels={"y":"Mean Annual Wage ($k)","AIOE":"AIOE Score","LLM_BETA":"LLM Beta"},
        color_continuous_scale="Viridis", opacity=0.75)
    scat_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    return html.Div([
        html.Div(style=CARD, children=[html.H3("Wage Distribution", style={"marginTop":0}), dcc.Graph(figure=hist_fig)]),
        html.Div(style=CARD, children=[
            html.H3("Wage vs. AI Exposure", style={"marginTop":0}),
            html.P("Hover any point to see the occupation. Color = LLM Beta.", style={"color":"#666","marginTop":0}),
            dcc.Graph(figure=scat_fig),
        ]),
    ])

def layout_regression():
    plot_df = coef_df[coef_df["Feature"] != "Intercept"].copy()
    colors  = ["#2e7d32" if v > 0 else "#c0504d" for v in plot_df["Coefficient"]]
    coef_fig = go.Figure(go.Bar(x=plot_df["Feature"], y=plot_df["Coefficient"],
        marker_color=colors, text=[str(v) for v in plot_df["Coefficient"]], textposition="outside"))
    coef_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
        yaxis=dict(title="Coefficient", showgrid=True, gridcolor="#eee", zeroline=True, zerolinecolor="#aaa"))

    return html.Div([
        html.Div(style=CARD, children=[
            html.H3("OLS Regression Coefficients", style={"marginTop":0}),
            html.P("Target: log(annual mean wage). Controls: log employment + major occupational group.", style={"color":"#666","marginTop":0}),
            dcc.Graph(figure=coef_fig),
        ]),
        html.Div(style=CARD, children=[
            html.H3("Coefficient Table", style={"marginTop":0}),
            dash_table.DataTable(
                data=coef_df.to_dict("records"),
                columns=[{"name":c,"id":c} for c in coef_df.columns],
                style_cell={"textAlign":"left","padding":"10px"},
                style_header={"backgroundColor":"#1f4e79","color":"white","fontWeight":"bold"},
                style_data_conditional=[
                    {"if":{"filter_query":"{Coefficient} > 0","column_id":"Coefficient"},"color":"#2e7d32","fontWeight":"bold"},
                    {"if":{"filter_query":"{Coefficient} < 0","column_id":"Coefficient"},"color":"#c0504d","fontWeight":"bold"},
                ],
            ),
        ]),
    ])

def layout_models():
    r2_fig = go.Figure(go.Bar(
        x=list(model_results.keys()),
        y=[model_results[n]["Test R2"] for n in model_results],
        marker_color=[MODEL_COLORS[n] for n in model_results],
        text=[str(model_results[n]["Test R2"]) for n in model_results],
        textposition="outside",
    ))
    r2_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
        yaxis=dict(title="Test R2", showgrid=True, gridcolor="#eee",
                   range=[0, max(r["Test R2"] for r in model_results.values())*1.2]))

    imp_fig = go.Figure(go.Bar(x=rf_importances.values, y=rf_importances.index,
        orientation="h", marker_color="#2e7d32",
        text=[f"{v:.3f}" for v in rf_importances.values], textposition="outside"))
    imp_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
        xaxis=dict(title="Importance", showgrid=True, gridcolor="#eee"))

    return html.Div([
        html.Div(style=CARD, children=[
            html.H3("Select Model", style={"marginTop":0}),
            dcc.Dropdown(id="model-select",
                options=[{"label":k,"value":k} for k in models],
                value="Random Forest", clearable=False),
            html.Div(id="metric-cards", style={"marginTop":"16px"}),
        ]),
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"20px"}, children=[
            html.Div(style=CARD, children=[html.H3("Test R2 Comparison", style={"marginTop":0}), dcc.Graph(figure=r2_fig)]),
            html.Div(style=CARD, children=[html.H3("Feature Importance (Random Forest)", style={"marginTop":0}), dcc.Graph(figure=imp_fig)]),
        ]),
        html.Div(style=CARD, children=[html.H3("Residuals vs. Fitted", style={"marginTop":0}), dcc.Graph(id="residual-plot")]),
    ])

def layout_quadrant():
    scat_fig = px.scatter(df, x="AIOE", y=df["A_MEAN"]/1000, color="Quadrant",
        hover_name="OCC_TITLE", hover_data={"AIOE":":.3f","LLM_BETA":":.3f","A_MEAN":":,.0f","Quadrant":False},
        color_discrete_map=QUAD_COLORS, labels={"y":"Mean Annual Wage ($k)","AIOE":"AIOE Score"}, opacity=0.8)
    scat_fig.add_vline(x=med_aioe, line_dash="dash", line_color="#999", annotation_text="Median AIOE")
    scat_fig.add_hline(y=med_wage/1000, line_dash="dash", line_color="#999", annotation_text="Median Wage")
    scat_fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")

    counts = df["Quadrant"].value_counts().reset_index()
    counts.columns = ["Quadrant","Count"]
    bar_fig = px.bar(counts, x="Quadrant", y="Count", color="Quadrant", color_discrete_map=QUAD_COLORS)
    bar_fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(showgrid=True, gridcolor="#eee"))

    return html.Div([
        html.Div(style=CARD, children=[
            html.H3("Quadrant Analysis", style={"marginTop":0}),
            html.P("Split at median AIOE and median wage. Hover for occupation details.", style={"color":"#666","marginTop":0}),
            dcc.Graph(figure=scat_fig),
        ]),
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"20px"}, children=[
            html.Div(style=CARD, children=[html.H3("Occupations per Quadrant", style={"marginTop":0}), dcc.Graph(figure=bar_fig)]),
            html.Div(style=CARD, children=[
                html.H3("Explore a Quadrant", style={"marginTop":0}),
                dcc.Dropdown(id="quad-select",
                    options=[{"label":q,"value":q} for q in QUAD_COLORS],
                    value="High AI / Low Pay", clearable=False),
                html.Div(id="quad-table", style={"marginTop":"16px"}),
            ]),
        ]),
    ])

def layout_lookup():
    return html.Div([
        html.Div(style=CARD, children=[
            html.H3("Occupation Explorer", style={"marginTop":0}),
            html.P("Search any occupation to see AI exposure scores, wages, and predictions from all four models.",
                   style={"color":"#666","marginTop":0}),
            dcc.Dropdown(id="occ-select",
                options=[{"label":t,"value":t} for t in sorted(df["OCC_TITLE"].unique())],
                placeholder="Search for an occupation...", clearable=True),
            html.Div(id="occ-result", style={"marginTop":"24px"}),
        ]),
    ])

app = dash.Dash(__name__, title="AI Exposure & Occupational Wages")
server = app.server

app.layout = html.Div(
    style={"fontFamily":"sans-serif","background":"#f4f6fa","minHeight":"100vh"},
    children=[
        html.Div(style=HEADER_STYLE, children=[
            html.H1("AI Exposure & Occupational Wages", style={"margin":0,"fontSize":"1.8rem"}),
            html.P("IEOR 142A · Spring 2026 · Interactive Dashboard", style={"margin":"6px 0 0","opacity":0.85}),
        ]),
        html.Div(style={"maxWidth":"1300px","margin":"0 auto","padding":"0 24px 40px"}, children=[
            dcc.Tabs(id="tabs", value="tab-explore", style={"marginBottom":"24px"}, children=[
                dcc.Tab(label="Explore Data",      value="tab-explore"),
                dcc.Tab(label="Regression",        value="tab-regression"),
                dcc.Tab(label="Model Comparison",  value="tab-models"),
                dcc.Tab(label="Quadrant Analysis", value="tab-quadrant"),
                dcc.Tab(label="Occupation Lookup", value="tab-lookup"),
            ]),
            html.Div(id="tab-content", children=layout_explore()),
        ]),
    ]
)

@app.callback(Output("tab-content","children"), Input("tabs","value"))
def render_tab(tab):
    if tab == "tab-explore":    return layout_explore()
    if tab == "tab-regression": return layout_regression()
    if tab == "tab-models":     return layout_models()
    if tab == "tab-quadrant":   return layout_quadrant()
    if tab == "tab-lookup":     return layout_lookup()
    return layout_explore()

@app.callback(Output("metric-cards","children"), Output("residual-plot","figure"), Input("model-select","value"))
def update_model(name):
    r = model_results[name]
    cards = html.Div([
        metric_card("Train R2",  r["Train R2"],  "#1f4e79"),
        metric_card("Test R2",   r["Test R2"],   "#2e7d32"),
        metric_card("Test RMSE", r["Test RMSE"], "#e8a33d"),
        metric_card("Test MAE",  r["Test MAE"],  "#c0504d"),
    ])
    resid = y_test - r["predictions"]
    fig = px.scatter(x=r["predictions"], y=resid, opacity=0.7,
        labels={"x":"Predicted log(wage)","y":"Residual"},
        color_discrete_sequence=[MODEL_COLORS[name]])
    fig.add_hline(y=0, line_dash="dash", line_color="#999")
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    return cards, fig

@app.callback(Output("quad-table","children"), Input("quad-select","value"))
def quad_table(quadrant):
    sub = df[df["Quadrant"]==quadrant][["OCC_TITLE","A_MEAN","AIOE","LLM_BETA"]].copy()
    sub["A_MEAN"]   = sub["A_MEAN"].apply(lambda x: f"${x:,.0f}")
    sub["AIOE"]     = sub["AIOE"].round(3)
    sub["LLM_BETA"] = sub["LLM_BETA"].round(3)
    sub.columns     = ["Occupation","Mean Wage","AIOE","LLM Beta"]
    return dash_table.DataTable(
        data=sub.to_dict("records"),
        columns=[{"name":c,"id":c} for c in sub.columns],
        page_size=8, sort_action="native", filter_action="native",
        style_cell={"textAlign":"left","padding":"8px","fontSize":"13px"},
        style_header={"backgroundColor":QUAD_COLORS[quadrant],"color":"white","fontWeight":"bold"},
    )

@app.callback(Output("occ-result","children"), Input("occ-select","value"))
def occ_result(title):
    if not title:
        return html.P("Select an occupation above to see details.", style={"color":"#999"})
    row  = df[df["OCC_TITLE"]==title].iloc[0]
    x_in = np.array([[row["AIOE"], row["LLM_BETA"], row["LLM_GAMMA"], row["LOG_EMP"]]])
    preds = {name: np.exp(m.predict(x_in)[0]) for name, m in models.items()}

    pred_fig = go.Figure(go.Bar(
        x=list(preds.keys()), y=list(preds.values()),
        marker_color=[MODEL_COLORS[n] for n in preds],
        text=[f"${v:,.0f}" for v in preds.values()], textposition="outside",
    ))
    pred_fig.add_hline(y=row["A_MEAN"], line_dash="dash", line_color="#333",
                       annotation_text=f"Actual: ${row['A_MEAN']:,.0f}")
    pred_fig.update_layout(title="Predicted vs. Actual Wage by Model",
        plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
        yaxis=dict(title="Annual Wage ($)", showgrid=True, gridcolor="#eee"))

    return html.Div([
        html.H4(title, style={"color":"#1f4e79"}),
        html.Div([
            metric_card("Mean Wage",  f"${row['A_MEAN']:,.0f}", "#1f4e79"),
            metric_card("AIOE",       f"{row['AIOE']:.3f}",     "#2e7d32"),
            metric_card("LLM Beta",   f"{row['LLM_BETA']:.3f}", "#c0504d"),
            metric_card("LLM Gamma",  f"{row['LLM_GAMMA']:.3f}","#e8a33d"),
            metric_card("Employment", f"{int(row['TOT_EMP']):,}","#7f7f7f"),
            metric_card("Quadrant",   row["Quadrant"],           "#555"),
        ]),
        dcc.Graph(figure=pred_fig),
    ])

if __name__ == "__main__":
    app.run(debug=False, port=8050)
