from app.models.enums import Role


def _register(client, email, org):
    return client.post("/api/v1/auth/register", json={
        "email": email, "password": "supersecret", "full_name": "x", "organization_name": org,
    }).json()["data"]


def test_cross_tenant_access_is_hidden(client):
    a = _register(client, "owner@a.io", "OrgA")
    b = _register(client, "owner@b.io", "OrgB")
    a_org = client.get("/api/v1/organizations",
                       headers={"Authorization": f"Bearer {a['access_token']}"}).json()["data"][0]["id"]

    # B is not a member of OrgA -> must look like it doesn't exist (404, not 403)
    r = client.get(f"/api/v1/organizations/{a_org}/workspaces",
                   headers={"Authorization": f"Bearer {b['access_token']}"})
    assert r.status_code == 404
    # A can see its own
    assert client.get(f"/api/v1/organizations/{a_org}/workspaces",
                      headers={"Authorization": f"Bearer {a['access_token']}"}).status_code == 200


def test_owner_can_create_but_viewer_cannot(client, add_membership):
    a = _register(client, "owner@a.io", "OrgA")
    a_org = client.get("/api/v1/organizations",
                       headers={"Authorization": f"Bearer {a['access_token']}"}).json()["data"][0]["id"]

    # owner creates a workspace -> allowed
    r = client.post(f"/api/v1/organizations/{a_org}/workspaces",
                    json={"name": "Research", "slug": "research"},
                    headers={"Authorization": f"Bearer {a['access_token']}"})
    assert r.status_code == 201, r.text

    # viewer C seeded into OrgA -> forbidden to create
    c = _register(client, "viewer@c.io", "OrgC")
    add_membership(c["user"]["id"], a_org, Role.VIEWER)
    r = client.post(f"/api/v1/organizations/{a_org}/workspaces",
                    json={"name": "Nope", "slug": "nope"},
                    headers={"Authorization": f"Bearer {c['access_token']}"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden"
