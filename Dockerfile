# amd64 only: antimony and libroadrunner publish no arm64 Linux wheels.
FROM --platform=linux/amd64 python:3.11-slim

# tellurium ships compiled wheels that need libgomp, libxml2 and libexpat at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libexpat1 libgomp1 libxml2 make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY Makefile ./
COPY common ./common
COPY sim ./sim
COPY analysis ./analysis
COPY mech ./mech
COPY design ./design
COPY data_qc ./data_qc
COPY tests ./tests

ENV PYTHON=python
ENV MPLBACKEND=Agg

RUN mkdir -p data results

CMD ["make", "all"]
