"""Unit tests for Stage 1.5 deterministic role-family clustering."""

from role_scout.clustering import (
    cluster_postings,
    extract_variant_label,
    interleave_by_company,
    jd_similarity,
    normalize_role_title,
)
from role_scout.models import JobPosting


def _job(
    company: str,
    title: str,
    *,
    ext_id: str = "1",
    location: str = "United States",
    jd: str = "",
) -> JobPosting:
    return JobPosting(
        ats="greenhouse",
        company=company,
        external_id=ext_id,
        title=title,
        location=location,
        url=f"https://example.com/{company.lower()}/{ext_id}",
        description_text=jd,
    )


def test_normalize_role_title_strips_verticals_and_preserves_tracks() -> None:
    c1, d1 = normalize_role_title("Delivery Solutions Architect - Public Sector (Federal, State, Local)")
    c2, d2 = normalize_role_title("Delivery Solutions Architect - Digital Native Business")
    assert c1 == c2 == "delivery solutions architect"
    assert d1 == d2 == "Delivery Solutions Architect"

    c_sr1, d_sr1 = normalize_role_title("Sr. Forward Deployed Engineer (FDE) - Digital Native Business")
    c_sr2, d_sr2 = normalize_role_title("Senior Forward Deployed Engineer (Retail)")
    assert c_sr1 == c_sr2 == "senior forward deployed engineer"
    assert d_sr1 == d_sr2 == "Senior Forward Deployed Engineer"

    # Management prefix must not be stripped at comma
    c_mgr, d_mgr = normalize_role_title("Manager, Delivery Solutions Architects - Healthcare & Life Sciences (HLS)")
    assert c_mgr == "manager, delivery solutions architects"
    assert d_mgr == "Manager, Delivery Solutions Architects"
    assert c_mgr != c1

    # Pipe-delimited regional variants
    c_pipe, d_pipe = normalize_role_title("Senior Solutions Engineer, Acquisition | East Coast | Remote")
    assert c_pipe == "senior solutions engineer"
    assert d_pipe == "Senior Solutions Engineer"


def test_cluster_postings_groups_vertical_and_regional_clones() -> None:
    shared_dsa_jd = " ".join(
        [
            (
                "Northwind Delivery Solutions Architects partner post-sale with enterprise customers "
                "to architect data lakehouse pipelines, govern security posture, build Python and SQL "
                "prototypes, guide executive technical strategy, and accelerate production adoption "
                "across cloud infrastructure platforms."
            )
        ]
        * 3
    )
    postings = [
        _job("Northwind", "Delivery Solutions Architect - Public Sector", ext_id="1", location="United States", jd=shared_dsa_jd),
        _job("Northwind", "Delivery Solutions Architect - Digital Native Business", ext_id="2", location="United States (Remote)", jd=shared_dsa_jd),
        _job("Northwind", "Delivery Solutions Architect - Financial Services", ext_id="3", location="Remote - Texas", jd=shared_dsa_jd),
        _job("Northwind", "Manager, Delivery Solutions Architects - HLS", ext_id="4", location="United States", jd=shared_dsa_jd),
        _job("Contoso", "Solutions Architect - Central", ext_id="5", location="Remote - US"),
        _job("Contoso", "Solutions Architect - East", ext_id="6", location="Remote - US"),
        _job("Contoso", "Solutions Architect - West", ext_id="7", location="Remote - US"),
    ]

    clusters = cluster_postings(postings)
    assert len(clusters) == 3

    dsa_cluster = clusters[0]
    assert dsa_cluster.company == "Northwind"
    assert dsa_cluster.display_title == "Delivery Solutions Architect"
    assert len(dsa_cluster.openings) == 3
    # Prefers broadest Remote + US location as representative
    assert dsa_cluster.representative.external_id == "2"

    mgr_cluster = clusters[1]
    assert mgr_cluster.display_title == "Manager, Delivery Solutions Architects"
    assert len(mgr_cluster.openings) == 1

    contoso_cluster = clusters[2]
    assert contoso_cluster.company == "Contoso"
    assert len(contoso_cluster.openings) == 3


def test_cluster_postings_splits_divergent_specialist_jds() -> None:
    aws_infra_jd = (
        "Specialist Solutions Architect focused on AWS networking, VPC peering, PrivateLink, "
        "IAM roles, KMS encryption, Terraform automation, EKS clusters, EC2 sizing, S3 bucket "
        "policies, Transit Gateway routing, cloud security posture, and enterprise AWS deployments "
        "with hands-on CloudFormation and CDK experience across multi-account landing zones."
    )
    aiml_jd = (
        "Specialist Solutions Architect focused on generative AI, large language model fine-tuning, "
        "PyTorch distributed training, vector embeddings, RAG evaluation, MLflow model registry, "
        "GPU inference optimization, CUDA kernels, transformer quantization, feature stores, "
        "and deep learning computer vision pipelines for healthcare genomics research."
    )
    assert jd_similarity(aws_infra_jd, aiml_jd) < 0.55

    p1 = _job("Northwind", "Specialist Solutions Architect - AWS Infrastructure", ext_id="10", jd=aws_infra_jd)
    p2 = _job("Northwind", "Specialist Solutions Architect - AI/ML", ext_id="11", jd=aiml_jd)

    clusters = cluster_postings([p1, p2])
    assert len(clusters) == 2
    assert clusters[0].cluster_key != clusters[1].cluster_key
    assert "AWS Infrastructure" in clusters[0].display_title
    assert "AI/ML" in clusters[1].display_title


def test_interleave_by_company_round_robin() -> None:
    postings = [
        _job("Northwind", "Delivery Solutions Architect - Retail", ext_id="1"),
        _job("Northwind", "Solutions Architect - FinTech", ext_id="2"),
        _job("Northwind", "Forward Deployed Engineer - PubSec", ext_id="3"),
        _job("Nimbus", "Resident Solutions Architect", ext_id="4"),
        _job("Acme", "Senior Solutions Architect - PubSec", ext_id="5"),
    ]
    clusters = cluster_postings(postings)
    ordered = interleave_by_company(clusters)
    assert [c.company for c in ordered] == [
        "Northwind",
        "Nimbus",
        "Acme",
        "Northwind",
        "Northwind",
    ]


def test_extract_variant_label() -> None:
    j1 = _job("Northwind", "Delivery Solutions Architect - Public Sector (SLED)")
    assert extract_variant_label(j1, "Delivery Solutions Architect") == "Public Sector (SLED)"

    j2 = _job("Northwind", "Senior Forward Deployed Engineer (Retail)")
    assert extract_variant_label(j2, "Senior Forward Deployed Engineer") == "Retail"

    j3 = _job("Nimbus", "Enterprise Solutions Engineer, East")
    assert extract_variant_label(j3, "Enterprise Solutions Engineer") == "East"
