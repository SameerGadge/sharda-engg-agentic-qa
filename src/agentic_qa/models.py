from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class LinkInfo(BaseModel):
    text: str
    href: str
    target: str | None = None
    rel: str | None = None


class FormFieldInfo(BaseModel):
    tag: str
    name: str | None = None
    field_type: str | None = None
    required: bool = False
    options: list[str] = Field(default_factory=list)


class FormInfo(BaseModel):
    form_id: str | None = None
    novalidate: bool = False
    fields: list[FormFieldInfo] = Field(default_factory=list)
    error_element_id: str | None = None
    submit_text: str | None = None


class MediaInfo(BaseModel):
    kind: Literal["img", "video"]
    src: str | None = None
    poster: str | None = None
    alt: str | None = None
    loaded: bool | None = None


class ViewportMetrics(BaseModel):
    width: int
    height: int
    scroll_width: int
    client_width: int
    has_horizontal_overflow: bool


class PageInventory(BaseModel):
    url: str
    title: str
    meta_description: str | None = None
    canonical_url: str | None = None
    headings: list[str] = Field(default_factory=list)
    nav_links: list[LinkInfo] = Field(default_factory=list)
    hash_anchors: list[str] = Field(default_factory=list)
    unresolved_hash_anchors: list[str] = Field(default_factory=list)
    tel_links: list[LinkInfo] = Field(default_factory=list)
    wa_links: list[LinkInfo] = Field(default_factory=list)
    forms: list[FormInfo] = Field(default_factory=list)
    media: list[MediaInfo] = Field(default_factory=list)
    iframe_titles: list[str] = Field(default_factory=list)
    desktop_metrics: ViewportMetrics
    mobile_metrics: ViewportMetrics
    first_party_console_errors: list[str] = Field(default_factory=list)
    first_party_http_errors: list[str] = Field(default_factory=list)


class TestCaseSpec(BaseModel):
    id: str = Field(description="Short kebab-case identifier, e.g. keyboard-nav-focus")
    title: str
    category: Literal["functional", "responsive", "accessibility", "links", "assets", "edge_case"]
    priority: Literal["high", "medium", "low"]
    steps: list[str]
    expected_outcome: str
    selectors: list[str] = Field(default_factory=list)


class TestPlan(BaseModel):
    target_url: str
    summary: str
    cases: list[TestCaseSpec] = Field(min_length=1, max_length=10)


class FailureDetail(BaseModel):
    test_name: str
    message: str


class ExecutionResult(BaseModel):
    exit_code: int
    total: int
    passed: int
    failed: int
    errors: int
    skipped: int
    duration_seconds: float
    test_file_path: str
    junit_xml_path: str
    stdout: str
    stderr: str
    failures: list[FailureDetail] = Field(default_factory=list)


class TriagedFinding(BaseModel):
    test_name: str
    classification: Literal[
        "real_bug",
        "test_flaky_or_broken_script",
        "selector_drift",
        "environment_or_third_party",
    ]
    severity: Literal["high", "medium", "low"]
    root_cause: str
    suggested_fix: str


class TriageReport(BaseModel):
    overall_status: Literal["healthy", "issues_found", "test_generation_error"]
    summary: str
    findings: list[TriagedFinding] = Field(default_factory=list)
    should_open_issue: bool = False
    recommended_issue_title: str = ""
    recommended_issue_body: str = ""


class QAState(TypedDict, total=False):
    """Shared state passed across Phase 2A LangGraph nodes."""

    base_url: str
    fixtures_dir: str
    output_dir: str
    model_name: str
    publish_issue: bool
    inventory: dict
    plan: dict
    generated_test_code: str
    generated_test_path: str
    execution: dict
    triage: dict
    report_path: str
    issue_draft_path: str
    issue_url: str | None
