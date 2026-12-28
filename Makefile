PYTHON ?= python
DEMO_DIR := $(CURDIR)/demo_run
DEMO_ENV := FRAUD_WORKDIR=$(DEMO_DIR)

.PHONY: all data features train figures demo clean-demo

# Pipeline complet sur les vraies données (data/raw/Base.csv)
all: data features train figures

data:
	$(PYTHON) -m src.data.make_dataset

features:
	$(PYTHON) -m src.features.build_features

train:
	$(PYTHON) -m src.models.train_model

figures:
	$(PYTHON) -m src.visualization.visualize

# Essai rapide sur un faux CSV (aucun téléchargement nécessaire), écrit dans demo_run/
demo:
	$(PYTHON) tests/make_fake_csv.py --rows 100000 --out $(DEMO_DIR)/data/raw/Base.csv
	$(DEMO_ENV) $(PYTHON) -m src.data.make_dataset
	$(DEMO_ENV) $(PYTHON) -m src.features.build_features
	$(DEMO_ENV) $(PYTHON) -m src.models.train_model --no-tuning
	$(DEMO_ENV) $(PYTHON) -m src.visualization.visualize

clean-demo:
	rm -rf $(DEMO_DIR)
