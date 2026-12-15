.PHONY: all list tidy tidy-check fix fmt fmt-check build vet test lint clean

# Default target: CI-equivalent local verification across all discovered modules.
all: fix fmt build vet test lint

list:
	@bash scripts/check-modules.sh list

tidy:
	@bash scripts/check-modules.sh tidy

tidy-check:
	@bash scripts/check-modules.sh tidy-check

fix:
	@bash scripts/check-modules.sh fix

fmt:
	@bash scripts/check-modules.sh fmt

fmt-check:
	@bash scripts/check-modules.sh fmt-check

build:
	@bash scripts/check-modules.sh build

vet:
	@bash scripts/check-modules.sh vet

test:
	@bash scripts/check-modules.sh test

lint:
	@bash scripts/check-modules.sh lint

clean:
	@bash scripts/check-modules.sh clean
