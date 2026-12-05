# ADR 0002 — Authentication, token lifecycle, and multi-tenant RBAC

## Status
Accepted — Milestone 2.

## Decision
- **Stateless access + stateful refresh.** Short-lived JWT access tokens carry
  `sub`/`type`/`jti`. Refresh tokens are recorded in `refresh_tokens`; refresh
  **rotates** (old `jti` revoked, new issued) and logout revokes the `jti`.
- **Tenancy gate.** `get_org_membership` loads the caller's membership for the
  org in the path and returns **404 (not 403)** for non-members, so one tenant
  cannot probe the existence of another's resources.
- **RBAC.** `require_role(min)` compares a rank map (viewer<editor<admin<owner).
  Authorization is enforced server-side in dependencies, never in the client.
- **Error envelope + request IDs.** All errors map to `{error:{code,message}}`;
  an `X-Request-ID` is attached per request and bound to a logging contextvar.

## Verification
`tests/integration` (SQLite, get_db overridden): registration→tenant creation,
duplicate-email conflict, wrong-password rejection, access-only `/me`, refresh
rotation + old-token revocation, logout revocation, cross-tenant 404, and
viewer-forbidden / owner-allowed workspace creation.

## Notes
Access-token revocation is not instant (stateless by design); short TTL bounds
the window. A denylist/introspection cache can be added if hard revocation is
required.
