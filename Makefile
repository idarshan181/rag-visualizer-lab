.PHONY: up down test test-int dev mock logs scan hooks

up:
	docker compose up -d --build --wait

down:
	docker compose down -v

test:
	! grep -n '5432:' compose.yaml  # host port 5432 stays free
	cd server && uv run --extra test pytest

test-int:
	cd server && uv run --extra test pytest -m integration

dev:
	cd server && uv run python -m app

mock:
	node tools/mock-server.mjs

logs:
	docker compose logs -f

scan:
	gitleaks detect --no-banner --redact

hooks:
	git config core.hooksPath .githooks
