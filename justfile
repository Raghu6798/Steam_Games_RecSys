set shell := ["powershell.exe", "-c"]

default:
    @just --list

install:
    pip install -r requirements.txt

infra:
    tofu apply -chdir=infra
