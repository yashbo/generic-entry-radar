.PHONY: install lint type test api ui docker
install:
	pip install -r requirements-dev.txt && pip install -e . --no-deps
lint:
	ruff check .
type:
	mypy
test:
	pytest --cov=entry_radar -q
api:
	uvicorn entry_radar.api.main:app --reload
ui:
	streamlit run app.py
docker:
	docker build -t entry-radar . && docker run -p 8000:8000 entry-radar api
