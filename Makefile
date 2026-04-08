# RetainIQ

.PHONY: setup data train run clean

## ─── Setup ──────────────────────────────────────────────
setup:
	@echo "📦 Installing dependencies..."
	pip install -r requirements.txt
	@echo "✅ Setup complete."

## ─── Data Generation ────────────────────────────────────
data:
	@echo "🗃️  Generating e-commerce dataset..."
	python data/generate_ecommerce_data.py
	@echo "✅ Dataset created at data/ecommerce_churn.csv"

## ─── Model Training ─────────────────────────────────────
train:
	@echo "🤖 Training ML models..."
	python src/train_ecommerce_models.py
	@echo "✅ Models saved to models/"

## ─── Run App ─────────────────────────────────────────────
run:
	@echo "🚀 Launching RetainIQ..."
	streamlit run app.py

## ─── Full Setup (first time) ────────────────────────────
init: setup data train
	@echo "🎉 RetainIQ ready! Run 'make run' to start."

## ─── Clean ───────────────────────────────────────────────
clean:
	@find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null; true
	@find . -name "*.pyc" -delete 2>/dev/null; true
	@find . -name ".DS_Store" -delete 2>/dev/null; true
	@echo "🧹 Cleaned."
