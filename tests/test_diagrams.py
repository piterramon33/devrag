"""Diagram parsers: Mermaid, PlantUML and draw.io become components and relations."""

from __future__ import annotations

import base64
import zlib
from urllib.parse import quote

from devrag.ingest.diagrams import (
    chunks_from_source,
    parse_diagram,
    parse_drawio,
    parse_mermaid,
    parse_plantuml,
    render_graph,
)

FLOW = """---
title: Checkout platform
---
flowchart LR
    %% a comment
    subgraph core["Core services"]
        CO["Checkout API (Python)"] -->|charge card| PAY[Payments Service]
        CO -- publishes OrderPlaced --> K[(Kafka)]
        CO -.-> CACHE{{Redis}}
    end
    GW[API Gateway] --> CO & INV[Inventory]
    K ==> NW[Worker]; NW -. email .-> SMTP>Mail relay]
    PAY <--> PG[(Postgres)]
    api-gateway --- legacy_mono
    classDef hot fill:#f00
"""


def edges(graph):
    return {(graph.nodes[e.src], graph.nodes[e.dst], e.label) for e in graph.edges}


def test_mermaid_flowchart_shapes_labels_chains_and_subgraphs():
    graph = parse_mermaid(FLOW)
    assert graph.title == "Checkout platform"
    found = edges(graph)
    assert ("Checkout API (Python)", "Payments Service", "charge card") in found
    assert ("Checkout API (Python)", "Kafka", "publishes OrderPlaced") in found
    assert ("Checkout API (Python)", "Redis", "") in found
    assert ("API Gateway", "Checkout API (Python)", "") in found
    assert ("API Gateway", "Inventory", "") in found
    assert ("Worker", "Mail relay", "email") in found
    assert graph.groups["Core services"] == ["CO", "PAY", "K", "CACHE"]
    both = next(e for e in graph.edges if graph.nodes[e.dst] == "Postgres")
    assert both.both
    undirected = next(e for e in graph.edges if e.src == "api-gateway")
    assert not undirected.directed
    assert "classDef" not in graph.nodes


def test_flowchart_renders_overview_and_one_chunk_per_component():
    chunks = render_graph(parse_mermaid(FLOW), "checkout")
    overview = chunks[0]
    assert overview.text.startswith("Architecture diagram: Checkout platform (Mermaid flowchart)")
    assert "- Checkout API (Python) -> Payments Service: charge card" in overview.text
    kafka = next(c for c in chunks if c.metadata.get("component") == "Kafka")
    assert "Kafka depends on (calls or sends to): Worker" in kafka.text
    assert "Kafka is used by (called from): Checkout API (Python)" in kafka.text
    assert "Kafka is part of Core services" in kafka.text
    assert kafka.section == "Checkout platform > Kafka"


def test_mermaid_sequence_keeps_order_and_marks_replies():
    source = """sequenceDiagram
    actor U as Shopper
    participant checkout-api as Checkout API
    U->>checkout-api: POST /orders
    alt declined
        checkout-api-->>U: 402
    else ok
        checkout-api-)Kafka: OrderPlaced
    end
    Note over U: done
"""
    graph = parse_mermaid(source)
    assert graph.ordered
    text = render_graph(graph, "order flow")[0].text
    assert "1. Shopper -> Checkout API: POST /orders" in text
    assert "2. Checkout API --> Shopper: 402" in text
    assert "3. Checkout API -> Kafka: OrderPlaced" in text
    assert "[alt: declined]" in text and "[note over U: done]" in text
    assert text.index("1. Shopper") < text.index("2. Checkout API") < text.index("3. Checkout API")
    # A reply is not a dependency of the responder on the caller.
    assert "Shopper depends on (calls or sends to): Checkout API" in text
    assert "Checkout API depends on (calls or sends to): Kafka" in text


def test_mermaid_state_and_er_diagrams():
    state = parse_mermaid(
        "stateDiagram-v2\n  [*] --> Pending\n  Pending --> Paid : payment captured\n  Paid --> [*]\n"
    )
    assert ("Pending", "Paid", "payment captured") in edges(state)
    er = parse_mermaid("erDiagram\n  CUSTOMER ||--o{ ORDER : places\n")
    assert ("CUSTOMER", "ORDER", "places") in edges(er)


def test_unsupported_mermaid_type_is_indexed_as_raw_text():
    assert parse_mermaid("classDiagram\n  A <|-- B") is None
    chunk = chunks_from_source("classDiagram\n  A <|-- B", "mermaid", "classes", 1, 2)[0]
    assert chunk.text.startswith("Diagram source: classes (mermaid)")
    assert chunk.metadata["diagram_kind"] == "mermaid (unparsed)"
    assert chunks_from_source("   ", "mermaid", "empty", 1, 1) == []


PUML = """@startuml
title Production deployment
package "Edge" {
  [API Gateway] as gw
  component "Web App" as web
}
node "Cluster" {
  component "Checkout API" as checkout
  database "Orders DB" as db
}
web --> gw : HTTPS
gw -down-> checkout : REST
checkout --> db : SQL
[Worker] <- checkout : events
note right of db : primary + 2 replicas
@enduml
"""


def test_plantuml_components_aliases_groups_and_arrow_direction():
    graph = parse_plantuml(PUML)
    assert graph.title == "Production deployment"
    assert not graph.ordered
    found = edges(graph)
    assert ("Web App", "API Gateway", "HTTPS") in found
    assert ("API Gateway", "Checkout API", "REST") in found
    assert ("Checkout API", "Orders DB", "SQL") in found
    assert ("Checkout API", "Worker", "events") in found, "a left-pointing arrow is reversed"
    assert graph.groups == {"Edge": ["gw", "web"], "Cluster": ["checkout", "db"]}
    assert graph.notes == ["primary + 2 replicas"]


def test_plantuml_sequence_is_ordered():
    source = '@startuml\nparticipant "Checkout API" as co\nactor User\nUser -> co : place order\nco -> PayGate ++ : authorise\nPayGate --> co -- : approved\n@enduml\n'
    graph = parse_plantuml(source)
    assert graph.ordered
    text = render_graph(graph, "seq")[0].text
    assert "1. User -> Checkout API: place order" in text
    assert "3. PayGate --> Checkout API: approved" in text
    assert "PayGate depends on" not in text


MODEL = """<mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>
<mxCell id="c1" value="VPC" style="swimlane" vertex="1" parent="1"/>
<mxCell id="a" value="Checkout&lt;br&gt;API" vertex="1" parent="c1"/>
<object label="Orders DB" id="b"><mxCell style="shape=cylinder" vertex="1" parent="c1"/></object>
<mxCell id="e1" value="writes" edge="1" source="a" target="b" parent="1"/>
<mxCell id="e2" edge="1" source="b" target="a" parent="1" style="endArrow=none"/>
<mxCell id="l2" value="replication" style="edgeLabel" vertex="1" parent="e2"/>
<mxCell id="e3" value="dangling" edge="1" source="a" parent="1"/>
</root></mxGraphModel>"""


def check_drawio(data: str, page: str) -> None:
    ((name, graph),) = parse_drawio(data)
    assert name == page
    assert ("Checkout API", "Orders DB", "writes") in edges(graph)
    assert ("Orders DB", "Checkout API", "replication") in edges(graph)
    assert graph.groups == {"VPC": ["a", "b"]}
    assert len(graph.edges) == 2, "an edge without a target is ignored"


def test_drawio_plain_and_compressed_pages():
    check_drawio(f'<mxfile><diagram name="Data flow">{MODEL}</diagram></mxfile>', "Data flow")
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed = base64.b64encode(
        deflate.compress(quote(MODEL, safe="").encode()) + deflate.flush()
    ).decode()
    check_drawio(f'<mxfile><diagram name="Packed">{packed}</diagram></mxfile>', "Packed")


def test_parse_diagram_picks_parser_by_extension():
    assert parse_diagram("a/flow.mmd", FLOW).metadata["format"] == "mermaid"
    assert parse_diagram("a/deploy.puml", PUML).metadata["format"] == "plantuml"
    doc = parse_diagram("a/data.drawio", f'<mxfile><diagram name="P">{MODEL}</diagram></mxfile>')
    assert doc.metadata["format"] == "drawio"
    assert "Checkout API" in doc.metadata["components"]
