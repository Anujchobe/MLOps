"""Create the lr-sweep data view, 5 Lens panels and the dashboard via Kibana's
saved-objects API. Fixed IDs + overwrite=true make it idempotent.

Usage: ES_PW=... python build_dashboard.py [--from ISO --to ISO]
"""
import base64, json, os, sys, urllib.request

KIBANA = "http://localhost:5601"
AUTH = base64.b64encode(f"elastic:{os.environ['ES_PW']}".encode()).decode()
DV = "lr-sweep"                      # data view id == title
T_FROM = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else "now-1h"
T_TO = sys.argv[sys.argv.index("--to") + 1] if "--to" in sys.argv else "now"


def put(type_, id_, attributes, references=()):
    req = urllib.request.Request(
        f"{KIBANA}/api/saved_objects/{type_}/{id_}?overwrite=true",
        data=json.dumps({"attributes": attributes, "references": list(references)}).encode(),
        headers={"Authorization": f"Basic {AUTH}", "kbn-xsrf": "true",
                 "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        print(f"{type_:14} {id_:24} -> {r.status}")


# ---- column builders (Lens "formBased" datasource) ----
def terms(field, size, order_col=None, alpha=False, label=None):
    order = {"type": "alphabetical", "fallback": True} if alpha else {"type": "column", "columnId": order_col}
    return {"label": label or f"Top {size} values of {field}", "dataType": "string" if field.endswith(".keyword") else "number",
            "customLabel": bool(label), "operationType": "terms", "scale": "ordinal", "sourceField": field, "isBucketed": True,
            "params": {"size": size, "orderBy": order, "orderDirection": "asc" if alpha else "desc",
                       "otherBucket": False, "missingBucket": False, "parentFormat": {"id": "terms"}}}


def metric(op, field, label=None):
    return {"label": label or f"{op.capitalize()} of {field}", "dataType": "number", "customLabel": bool(label), "operationType": op,
            "sourceField": field, "isBucketed": False, "scale": "ratio", "params": {"emptyAsNull": True}}


def lens(id_, title, vis_type, columns, order, visualization):
    layer = "layer1"
    attrs = {
        "title": title, "description": "", "visualizationType": vis_type,
        "state": {
            "datasourceStates": {"formBased": {"layers": {layer: {
                "columns": columns, "columnOrder": order, "incompleteColumns": {}}}}},
            "visualization": visualization, "query": {"query": "", "language": "kuery"},
            "filters": [], "internalReferences": [], "adHocDataViews": {}},
    }
    put("lens", id_, attrs, [{"type": "index-pattern", "id": DV, "name": f"indexpattern-datasource-layer-{layer}"}])


def xy(series, x, ys, split=None, values=False, fit_y=False):
    lyr = {"layerId": "layer1", "layerType": "data", "seriesType": series, "xAccessor": x,
           "accessors": ys, "position": "top", "showGridlines": False}
    if split:
        lyr["splitAccessor"] = split
    v = {"legend": {"isVisible": bool(split), "position": "bottom"}, "valueLabels": "show" if values else "hide",
         "preferredSeriesType": series, "layers": [lyr], "fittingFunction": "Linear",
         "axisTitlesVisibilitySettings": {"x": True, "yLeft": True, "yRight": False}}
    if fit_y:
        v["yLeftExtent"] = {"mode": "dataBounds"}
    return v


# ---- data view ----
put("index-pattern", DV, {"title": "lr-sweep", "name": "lr-sweep", "timeFieldName": "@timestamp"})

# 1. Best RMSE by model
lens("lr-p1-best-rmse", "Best RMSE by model", "lnsXY",
     {"x": terms("model.keyword", 4, "y", label="Model"), "y": metric("min", "rmse", "Min RMSE")}, ["x", "y"],
     xy("bar_horizontal", "x", ["y"], values=True))

# 2. RMSE vs regularization strength
lens("lr-p2-rmse-alpha", "RMSE vs regularization strength", "lnsXY",
     {"x": terms("alpha", 6, alpha=True, label="Alpha"), "b": terms("model.keyword", 4, "y", label="Model"),
      "y": metric("average", "rmse", "RMSE")}, ["x", "b", "y"],
     xy("line", "x", ["y"], "b", fit_y=True))

# 3. Sparsity induced by alpha  (headline finding: L1 zeroes coefficients, L2 does not)
lens("lr-p3-sparsity", "Sparsity induced by alpha", "lnsXY",
     {"x": terms("alpha", 6, alpha=True, label="Alpha"), "b": terms("model.keyword", 4, "y", label="Model"),
      "y": metric("average", "nonzero_coefs", "Nonzero coefficients")}, ["x", "b", "y"],
     xy("bar", "x", ["y"], "b"))

# 4. Run detail table
lens("lr-p4-run-detail", "Run detail", "lnsDatatable",
     {"a": terms("model.keyword", 4, "c", label="Model"), "b": terms("alpha", 6, alpha=True, label="Alpha"),
      "c": metric("min", "rmse", "RMSE"), "d": metric("max", "r2", "R²"),
      "e": metric("average", "fit_ms", "Fit time (ms)")}, ["a", "b", "c", "d", "e"],
     {"layerId": "layer1", "layerType": "data",
      "columns": [{"columnId": c} for c in "abcde"]})

# 5. Best R²
lens("lr-p5-best-r2", "Best R²", "lnsMetric",
     {"m": metric("max", "r2", "Best R²")}, ["m"],
     {"layerId": "layer1", "layerType": "data", "metricAccessor": "m"})

# saved query: isolate the underperforming configs (Python logs "WARNING", not "WARN")
put("query", "lr-low-r2", {"title": "low-r2 warnings", "description": "Runs with r2 < 0.3",
                           "query": {"query": 'log_level.keyword : "WARNING"', "language": "kuery"}})

# ---- dashboard ----
layout = [  # (id, x, y, w, h)
    ("lr-p5-best-r2", 0, 0, 12, 12), ("lr-p1-best-rmse", 12, 0, 36, 12),
    ("lr-p2-rmse-alpha", 0, 12, 24, 15), ("lr-p3-sparsity", 24, 12, 24, 15),
    ("lr-p4-run-detail", 0, 27, 48, 24)]
panels, refs = [], []
for i, (pid, x, y, w, h) in enumerate(layout, 1):
    panels.append({"type": "lens", "panelIndex": str(i), "gridData": {"x": x, "y": y, "w": w, "h": h, "i": str(i)},
                   "embeddableConfig": {"enhancements": {}}, "panelRefName": f"panel_{i}"})
    refs.append({"name": f"panel_{i}", "type": "lens", "id": pid})
put("dashboard", "lr-regularization-sweep", {
    "title": "LR Regularization Sweep",
    "description": "16-run OLS/Ridge/Lasso/ElasticNet sweep on load_diabetes, parsed by grok+kv",
    "panelsJSON": json.dumps(panels),
    "optionsJSON": json.dumps({"useMargins": True, "syncColors": True, "syncCursor": True,
                               "syncTooltips": False, "hidePanelTitles": False}),
    "timeRestore": True, "timeFrom": T_FROM, "timeTo": T_TO,
    "refreshInterval": {"pause": True, "value": 0},
    "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"query": "", "language": "kuery"}, "filter": []})},
}, refs)
