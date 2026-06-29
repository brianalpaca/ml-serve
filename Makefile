.PHONY: dev test demo docker-up docker-down train install install-demo

install:
	pip install -r requirements.txt

install-demo:
	pip install -r demo/requirements.txt

dev:
	uvicorn app.main:app --reload --port 8000

test:
	pytest tests/ -v

demo:
	streamlit run demo/streamlit_app.py

train:
	@curl -s -X POST http://localhost:8000/train | python3 -m json.tool

docker-up:
	docker-compose up --build -d

docker-down:
	docker-compose down

health:
	@curl -s http://localhost:8000/health | python3 -m json.tool

analytics:
	@curl -s http://localhost:8000/analytics | python3 -m json.tool
