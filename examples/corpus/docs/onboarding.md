# Engineering onboarding

Welcome to Acme Shop engineering. This page gets you from a new laptop to your first merged
change.

## Day one: local setup

1. Install Docker, Python 3.13, Node 24 and Go 1.25.
2. Clone the monorepo and run `make dev`. It starts Postgres, Kafka and a fake PayGate in
   Docker, then runs all three services with hot reload.
3. Open http://localhost:8080/health. Each service should report `ok`.
4. Place a test order with `make smoke`. You should see an email in the local mail catcher at
   http://localhost:8025.

If `make dev` fails with `port 5432 already in use`, stop your local Postgres first.

## How we work

- Trunk-based development: short-lived branches, one reviewer, squash merge.
- Every service has a `README.md` with its own run and test commands.
- Changes to public APIs or Kafka event schemas need an ADR in `docs/`.
- Deploys happen from `main` with `acmectl deploy <service>`; rollbacks use
  `acmectl rollback <service>`.

## Your first week

- Read the platform overview and the checkout sequence diagram in `architecture/`.
- Shadow the on-call engineer for one shift and read the three most recent incident reports.
- Pick a ticket labelled `good-first-change`. Most are in Notification Worker, which is the
  smallest service.

## On call

The rota is weekly, Monday to Monday. The on-call engineer carries the pager for all three
services. Start with the runbook that matches the alert name; if none matches, page the
service owner listed in the service README.
