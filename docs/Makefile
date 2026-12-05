.PHONY: env html publish live clean help fern-prepare fern-check fern-preview

REPO_ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))..
FERN_PROJECT := $(abspath $(REPO_ROOT)/build/fern-docs)
FERN ?= npm exec --yes --ignore-scripts --package=fern-api@latest -- fern
FERN_RELEASE_ARGS = $(if $(FERN_RELEASE_ROOT),--release-root "$(FERN_RELEASE_ROOT)") \
                    $(if $(FERN_RELEASE_REF),--release-ref "$(FERN_RELEASE_REF)")
export FERN_NO_VERSION_REDIRECTION := true

help:
	@echo "make env      : sync the docs dependency group via uv"
	@echo "make html     : build HTML site (incremental)"
	@echo "make publish  : build HTML site (strict, fails on warnings)"
	@echo "make live     : live-reload server at http://127.0.0.1:8000"
	@echo "make fern-prepare  Prepare the Fern project under build/fern-docs"
	@echo "make fern-check    Validate Fern navigation, Markdown and links"
	@echo "make fern-preview  Start the local Fern preview"
	@echo "make clean    : remove build artefacts"

env:
	cd $(REPO_ROOT) && uv sync --only-group docs

html: env
	cd $(REPO_ROOT) && uv run --only-group docs mkdocs build

publish: env
	cd $(REPO_ROOT) && uv run --only-group docs mkdocs build --strict

live: env
	cd $(REPO_ROOT) && uv run --only-group docs mkdocs serve

fern-prepare:
	cd "$(REPO_ROOT)" && uv run --locked --only-group docs python scripts/prepare_fern_docs.py --output "$(FERN_PROJECT)" $(FERN_RELEASE_ARGS)

fern-check: fern-prepare
	cd "$(FERN_PROJECT)" && $(FERN) check
	cd "$(FERN_PROJECT)" && $(FERN) docs md check
	cd "$(FERN_PROJECT)" && $(FERN) docs broken-links --strict

fern-preview: fern-prepare
	cd "$(FERN_PROJECT)" && $(FERN) docs dev

clean:
	rm -rf "$(REPO_ROOT)/site" "$(FERN_PROJECT)"
