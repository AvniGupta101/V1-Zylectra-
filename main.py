from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import pandas as pd
from datetime import datetime
import json, math, heapq

app = FastAPI()

# -------- Data Loading --------
occupancy_df = pd.read_csv("occupancy_logs.csv", encoding="utf-8")
occupancy_df["timestamp"] = pd.to_datetime(occupancy_df["timestamp"])
occupancy_df["hour"] = occupancy_df["timestamp"].dt.hour
occupancy_df["weekday"] = occupancy_df["timestamp"].dt.weekday
occupancy_df["occupancy_frac"] = occupancy_df["occupied_slots"] / occupancy_df["total_slots"]

ping_df = pd.read_csv("ping_logs.csv", encoding="utf-8")
ping_df["timestamp"] = pd.to_datetime(ping_df["timestamp"])

baseline_forecast = (
    occupancy_df.groupby(["charger_id", "weekday", "hour"])["occupancy_frac"]
    .mean()
    .reset_index()
)

# -------- Avni's Charger Status --------
class ChargerStatus(BaseModel):
    charger_id: str
    forecast_occupancy: float
    status: str

def get_charger_status() -> List[Dict]:
    now = datetime.utcnow()
    current_weekday = now.weekday()
    current_hour = now.hour
    results = []
    for charger_id in occupancy_df["charger_id"].unique():
        forecast_row = baseline_forecast[
            (baseline_forecast["charger_id"] == charger_id) &
            (baseline_forecast["weekday"] == current_weekday) &
            (baseline_forecast["hour"] == current_hour)
        ]
        forecast_occ = float(forecast_row["occupancy_frac"].values[0]) if not forecast_row.empty else 0.0
        charger_pings = ping_df[ping_df["charger_id"] == charger_id].sort_values("timestamp", ascending=False).head(3)
        if charger_pings["success_bool"].sum() == 0:
            status = "offline"
        elif charger_pings["response_ms"].mean() > 10000:
            status = "overloaded"
        else:
            status = "online"
        results.append({
            "charger_id": charger_id,
            "forecast_occupancy": forecast_occ,
            "status": status
        })
    return results

@app.get("/charger-status", response_model=List[ChargerStatus])
def charger_status():
    return get_charger_status()

# -------- Pranjal's Route Planner --------
with open("ev_models.json", encoding="utf-8") as f:
    ev_models = json.load(f)

with open("chargers_mock.json", encoding="utf-8") as f:
    chargers_mock = json.load(f)
    if isinstance(chargers_mock, dict):
        chargers_mock = chargers_mock.get("chargers", [])

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(a))

class RouteInput(BaseModel):
    start: List[float]      # [latitude, longitude]
    end: List[float]        # [latitude, longitude]
    soc_percent: float
    ev_model: str

@app.post("/plan-route")
def plan_route(data: RouteInput):
    if data.ev_model not in ev_models:
        raise HTTPException(status_code=400, detail="Unknown EV model")
    
    range_km = ev_models[data.ev_model]["range_km"] * (data.soc_percent / 100)

    for ch in chargers_mock:
        if "charger_id" in ch:
            ch["id"] = ch.pop("charger_id")

    status_map = {c["charger_id"]: c for c in get_charger_status()}
    online_chargers = [c for c in chargers_mock if status_map.get(c["id"], {}).get("status") == "online"]

    nodes = [{"id": "start", "latitude": data.start[0], "longitude": data.start[1]},
             {"id": "end", "latitude": data.end[0], "longitude": data.end[1]}] + online_chargers

    graph = {n["id"]: [] for n in nodes}
    for i, n1 in enumerate(nodes):
        for j, n2 in enumerate(nodes):
            if i != j:
                dist = haversine(n1["latitude"], n1["longitude"], n2["latitude"], n2["longitude"])
                if dist <= range_km:
                    graph[n1["id"]].append((n2["id"], dist))

    def dijkstra(start, end):
        heap = [(0, start, [])]
        visited = set()
        while heap:
            (cost, node, path) = heapq.heappop(heap)
            if node in visited:
                continue
            path = path + [node]
            if node == end:
                return (cost, path)
            visited.add(node)
            for adj, d in graph.get(node, []):
                heapq.heappush(heap, (cost + d, adj, path))
        return None

    result = dijkstra("start", "end")
    if not result:
        raise HTTPException(status_code=404, detail="No route found")

    total_distance, path = result
    route_coords = []
    for pid in path:
        node = next((n for n in nodes if n["id"] == pid), None)
        if node:
            route_coords.append({"latitude": node["latitude"], "longitude": node["longitude"], "type": "charger" if pid not in ["start", "end"] else pid})

    return {"route": route_coords, "total_distance_km": round(total_distance, 2)}

# -------- Samya's Charger Recommendations --------
class RecommendInput(BaseModel):
    user_latitude: float
    user_longitude: float
    max_distance_km: float

def normalize(values):
    min_v, max_v = min(values), max(values)
    if max_v == min_v:
        return [0.5 for _ in values]
    return [(v - min_v) / (max_v - min_v) for v in values]

@app.post("/recommend-chargers")
def recommend_chargers(data: RecommendInput):
    status_map = {c["charger_id"]: c for c in get_charger_status()}

    for ch in chargers_mock:
        if "charger_id" in ch:
            ch["id"] = ch.pop("charger_id")
        if "lon" in ch and "longitude" not in ch:
            ch["longitude"] = ch.pop("lon")
        if "lng" in ch and "longitude" not in ch:
            ch["longitude"] = ch.pop("lng")
        if "lat" in ch and "latitude" not in ch:
            ch["latitude"] = ch.pop("lat")

    online_chargers = [c for c in chargers_mock if status_map.get(c["id"], {}).get("status") == "online"]

    filtered = []
    for c in online_chargers:
        dist = haversine(data.user_latitude, data.user_longitude, c["latitude"], c["longitude"])
        if dist <= data.max_distance_km:
            crowd = status_map.get(c["id"], {}).get("forecast_occupancy", 0)
            filtered.append({
                "id": c["id"],
                "name": c.get("name", f"Charger {c['id']}"),
                "cost": c["cost_per_kwh"],
                "distance": dist,
                "crowd": 1 - crowd
            })

    if not filtered:
        return []

    costs = normalize([c["cost"] for c in filtered])
    distances = normalize([c["distance"] for c in filtered])
    crowds = normalize([c["crowd"] for c in filtered])

    for i, c in enumerate(filtered):
        c["score"] = round(0.5 * costs[i] + 0.3 * distances[i] + 0.2 * crowds[i], 2)

    return [{"id": c["id"], "name": c["name"], "score": c["score"]} for c in sorted(filtered, key=lambda x: x["score"], reverse=True)]

# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from typing import List, Dict
# import pandas as pd
# from datetime import datetime
# import json, math, heapq

# app = FastAPI()

# occupancy_df = pd.read_csv("occupancy_logs.csv")
# occupancy_df["timestamp"] = pd.to_datetime(occupancy_df["timestamp"])
# occupancy_df["hour"] = occupancy_df["timestamp"].dt.hour
# occupancy_df["weekday"] = occupancy_df["timestamp"].dt.weekday
# occupancy_df["occupancy_frac"] = occupancy_df["occupied_slots"] / occupancy_df["total_slots"]

# ping_df = pd.read_csv("ping_logs.csv")
# ping_df["timestamp"] = pd.to_datetime(ping_df["timestamp"])

# baseline_forecast = (
#     occupancy_df.groupby(["charger_id", "weekday", "hour"])["occupancy_frac"]
#     .mean()
#     .reset_index()
# )

# class ChargerStatus(BaseModel):
#     charger_id: str
#     forecast_occupancy: float
#     status: str

# def get_charger_status() -> List[Dict]:
#     now = datetime.utcnow()
#     current_weekday = now.weekday()
#     current_hour = now.hour
#     results = []
#     for charger_id in occupancy_df["charger_id"].unique():
#         forecast_row = baseline_forecast[
#             (baseline_forecast["charger_id"] == charger_id) &
#             (baseline_forecast["weekday"] == current_weekday) &
#             (baseline_forecast["hour"] == current_hour)
#         ]
#         forecast_occ = float(forecast_row["occupancy_frac"].values[0]) if not forecast_row.empty else 0.0
#         charger_pings = ping_df[ping_df["charger_id"] == charger_id].sort_values("timestamp", ascending=False).head(3)
#         if charger_pings["success_bool"].sum() == 0:
#             status = "offline"
#         elif charger_pings["response_ms"].mean() > 10000:
#             status = "overloaded"
#         else:
#             status = "online"
#         results.append({
#             "charger_id": charger_id,
#             "forecast_occupancy": forecast_occ,
#             "status": status
#         })
#     return results

# @app.get("/charger-status", response_model=List[ChargerStatus])
# def charger_status():
#     return get_charger_status()

# with open("ev_models.json") as f:
#     ev_models = json.load(f)

# with open("chargers_mock.json") as f:
#     chargers_mock = json.load(f)
#     if isinstance(chargers_mock, dict):
#         chargers_mock = chargers_mock.get("chargers", [])

# def haversine(lat1, lon1, lat2, lon2):
#     R = 6371
#     dlat = math.radians(lat2 - lat1)
#     dlon = math.radians(lon2 - lon1)
#     a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
#     return 2 * R * math.asin(math.sqrt(a))

# class RouteInput(BaseModel):
#     start: List[float]
#     end: List[float]
#     soc_percent: float
#     ev_model: str

# @app.post("/plan-route")
# def plan_route(data: RouteInput):
#     if data.ev_model not in ev_models:
#         raise HTTPException(status_code=400, detail="Unknown EV model")
    
#     range_km = ev_models[data.ev_model]["range_km"] * (data.soc_percent / 100)

#     for ch in chargers_mock:
#         if "charger_id" in ch:
#             ch["id"] = ch.pop("charger_id")

#     status_map = {c["charger_id"]: c for c in get_charger_status()}
#     online_chargers = [c for c in chargers_mock if status_map.get(c["id"], {}).get("status") == "online"]

#     nodes = [{"id": "start", "lat": data.start[0], "lng": data.start[1]},
#              {"id": "end", "lat": data.end[0], "lng": data.end[1]}] + online_chargers

#     graph = {n["id"]: [] for n in nodes}
#     for i, n1 in enumerate(nodes):
#         for j, n2 in enumerate(nodes):
#             if i != j:
#                 dist = haversine(n1["lat"], n1["lng"], n2["lat"], n2["lng"])
#                 if dist <= range_km:
#                     graph[n1["id"]].append((n2["id"], dist))

#     def dijkstra(start, end):
#         heap = [(0, start, [])]
#         visited = set()
#         while heap:
#             (cost, node, path) = heapq.heappop(heap)
#             if node in visited:
#                 continue
#             path = path + [node]
#             if node == end:
#                 return (cost, path)
#             visited.add(node)
#             for adj, d in graph.get(node, []):
#                 heapq.heappush(heap, (cost + d, adj, path))
#         return None

#     result = dijkstra("start", "end")
#     if not result:
#         raise HTTPException(status_code=404, detail="No route found")

#     total_distance, path = result
#     route_coords = []
#     for pid in path:
#         node = next((n for n in nodes if n["id"] == pid), None)
#         if node:
#             route_coords.append({"lat": node["lat"], "lng": node["lng"], "type": "charger" if pid not in ["start", "end"] else pid})

#     return {"route": route_coords, "total_distance_km": round(total_distance, 2)}

# class RecommendInput(BaseModel):
#     user_lat: float
#     user_lng: float
#     max_distance_km: float

# @app.post("/recommend-chargers")
# def recommend_chargers(data: RecommendInput):
#     status_map = {c["charger_id"]: c for c in get_charger_status()}

#     for ch in chargers_mock:
#         if "charger_id" in ch:
#             ch["id"] = ch.pop("charger_id")
#         if "lon" in ch and "lng" not in ch:
#             ch["lng"] = ch.pop("lon")

#     online_chargers = [c for c in chargers_mock if status_map.get(c["id"], {}).get("status") == "online"]

#     filtered = []
#     for c in online_chargers:
#         dist = haversine(data.user_lat, data.user_lng, c["lat"], c["lng"])
#         if dist <= data.max_distance_km:
#             crowd = status_map.get(c["id"], {}).get("forecast_occupancy", 0)
#             filtered.append({
#                 "id": c["id"],
#                 "name": c.get("name", f"Charger {c['id']}"),
#                 "cost": c["cost_per_kwh"],
#                 "distance": dist,
#                 "crowd": 1 - crowd
#             })

#     if not filtered:
#         return []

#     def normalize(values):
#         min_v, max_v = min(values), max(values)
#         if max_v == min_v:
#             return [0.9 - (0.01 * i) for i in range(len(values))]
#         return [(v - min_v) / (max_v - min_v) for v in values]

#     costs = normalize([c["cost"] for c in filtered])
#     distances = normalize([c["distance"] for c in filtered])
#     crowds = normalize([c["crowd"] for c in filtered])

#     for i, c in enumerate(filtered):
#         c["score"] = round(0.5 * costs[i] + 0.3 * distances[i] + 0.2 * crowds[i], 2)

#     return [{"id": c["id"],"name": c["name"], "score": c["score"]} for c in sorted(filtered, key=lambda x: x["score"], reverse=True)]
