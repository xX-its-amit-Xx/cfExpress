configfile: "config/workflow_config.yaml"


rule all:
    input:
        expand(
            "results/{sample}/evaluation/metrics.json",
            sample=config["samples"].keys(),
        )


rule download_gencode:
    output:
        "data/annotations/gencode.v44.annotation.gtf.gz",
    params:
        genome=config["genome"],
    shell:
        "cfexpress-download-gencode --genome {params.genome} --output {output}"


rule parse_tss:
    input:
        "data/annotations/gencode.v44.annotation.gtf.gz",
    output:
        "data/annotations/tss_{genome}.parquet",
    params:
        genome=config["genome"],
        gene_types=config.get("gene_types", ["protein_coding"]),
    script:
        "scripts/parse_tss.py"


rule extract_features:
    input:
        bam=lambda wc: config["samples"][wc.sample]["bam"],
        tss="data/annotations/tss_{genome}.parquet".format(genome=config["genome"]),
    output:
        "results/{sample}/features.parquet",
    params:
        tissue=config["tissue"],
        window_size=config.get("window_size", 1000),
        jobs=config.get("n_jobs", 4),
    shell:
        """
        cfexpress extract {input.bam} \
            --tss {input.tss} \
            --tissue {params.tissue} \
            --output {output} \
            --window-size {params.window_size} \
            --jobs {params.jobs}
        """


rule download_gtex:
    output:
        "data/expression/GTEx_median_tpm.gct.gz",
    params:
        version=config.get("gtex_version", "v8"),
    script:
        "scripts/download_gtex.py"


rule generate_labels:
    input:
        features="results/{sample}/features.parquet",
        gtex="data/expression/GTEx_median_tpm.gct.gz",
    output:
        "results/{sample}/labels.parquet",
    params:
        tissue=config["tissue"],
        tpm_threshold=config.get("tpm_threshold", 1.0),
    script:
        "scripts/generate_labels.py"


rule train_model:
    input:
        features="results/{sample}/features.parquet",
        labels="results/{sample}/labels.parquet",
    output:
        model_dir=directory("results/{sample}/model/"),
        metrics="results/{sample}/model/cv_metrics.json",
    params:
        run_shap=config.get("run_shap", True),
    shell:
        """
        cfexpress train {input.features} \
            --labels {input.labels} \
            --output-dir {output.model_dir} \
            --cv {("--shap" if snakemake.params.run_shap else "")}
        """


rule predict:
    input:
        bam=lambda wc: config["samples"][wc.sample]["bam"],
        model="results/{sample}/model/",
    output:
        "results/{sample}/predictions.tsv",
    shell:
        """
        cfexpress predict {input.bam} \
            --model-dir {input.model} \
            --output {output} \
            --format tsv
        """


rule evaluate:
    input:
        predictions="results/{sample}/predictions.tsv",
        labels="results/{sample}/labels.parquet",
    output:
        metrics="results/{sample}/evaluation/metrics.json",
        plots=directory("results/{sample}/evaluation/"),
    shell:
        """
        cfexpress evaluate {input.predictions} \
            --labels {input.labels} \
            --output-dir {output.plots}
        """
