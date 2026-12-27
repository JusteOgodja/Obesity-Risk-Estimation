from django.http import HttpResponseBadRequest, JsonResponse
from django.shortcuts import render, redirect
from django.views.decorators.http import require_GET, require_http_methods
from .inference import infer, models
from .profiles import PROFILES, TRACKS, LABELS, FIELDS

@require_GET
def home(request):
    return render(request, "home.html")

@require_GET
def prediction(request):
    cards = [
        {"key": key, "title": title, "values": [(FIELDS[field], value) for field, value in profile.items()]}
        for key, (title, profile) in PROFILES.items()
    ]
    response = render(request, "prediction.html", {"cards": cards, "tracks": TRACKS})
    response["Cache-Control"] = "no-store"
    return response

@require_http_methods(["GET", "POST"])
def result(request):
    if request.method == "GET":
        return redirect("prediction")
    allowed = {"profile", "track", "csrfmiddlewaretoken"}
    if (set(request.POST) - allowed or any(len(request.POST.getlist(key)) != 1 for key in request.POST)):
        return HttpResponseBadRequest("Only a predefined fictional scenario and a model variant are accepted.")
    key, track = request.POST.get("profile"), request.POST.get("track")
    if key not in PROFILES or track not in TRACKS:
        return HttpResponseBadRequest("Choose a predefined fictional scenario and model variant.")
    title, inputs = PROFILES[key]
    probabilities = infer(track, inputs)
    other_track = "lifestyle" if track == "all" else "all"
    alternate = infer(other_track, inputs)
    top = max(probabilities, key=probabilities.get)
    alternate_top = max(alternate, key=alternate.get)
    comparison = [
        {"label": LABELS[label], "primary": round(100 * probabilities[label], 2),
         "other": round(100 * alternate[label], 2)}
        for label in LABELS
    ]
    context = {
        "title": title, "track": TRACKS[track], "other_track": TRACKS[other_track],
        "top": LABELS[top], "alternate_top": LABELS[alternate_top],
        "score": round(100 * probabilities[top], 2),
        "comparison": comparison, "same_label": top == alternate_top,
        "inputs": [(FIELDS[field], value) for field, value in inputs.items()],
    }
    response = render(request, "result.html", context)
    response["Cache-Control"] = "no-store"
    return response

@require_GET
def about(request):
    return render(request, "about.html")

@require_GET
def health(request):
    return JsonResponse({"status": "ready", "schema": models()["schema_version"], "mode": "fictional-scenarios"})
