def test_issue_submission_flow(client):
    payload = {
        "title": "Major water leak on 5th Avenue",
        "description": "There is a major burst leading to flooding near the subway entrance.",
        "location": "5th Avenue and Main",
        "reporter_contact": "citizen@example.com",
    }

    response = client.post("/api/issues", json=payload)
    assert response.status_code == 201
    issue_id = response.get_json()["id"]

    tracker_response = client.get("/api/issues")
    assert tracker_response.status_code == 200
    issues = tracker_response.get_json()
    assert issues[0]["department"] == "Water Supply"

    detail_response = client.get(f"/api/issues/{issue_id}")
    assert detail_response.status_code == 200
    detail = detail_response.get_json()
    assert detail["severity_score"] >= 0
