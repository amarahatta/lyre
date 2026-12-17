@startuml system_architecture
skinparam shadowing false
skinparam dpi 150
skinparam defaultFontName Helvetica
skinparam defaultFontSize 12
skinparam componentStyle rectangle
skinparam ArrowColor #444444
skinparam ArrowThickness 1.3
skinparam component {
  BorderColor #555555
}
skinparam database {
  BorderColor #555555
}
skinparam package {
  BorderColor #999999
  FontStyle bold
  FontSize 13
}
skinparam cloud {
  BorderColor #777777
}
skinparam nodesep 30
skinparam ranksep 40

title Lyre: system architecture

actor "Student" as user

package "Interface" #F4F4F4 {
  component "Gradio app\n(Ask, Corpus explorer,\nEval set, Results)" as app #FFFFFF
  component "CLI\npython -m lyre ..." as cli #FFFFFF
}

package "Assistant core: answer(question, config A-D)" #FFF6EC {
  component "Configuration selector\nA Gemini 3.1  |  B Gemini 3.1 + RAG\nC Gemini 3.5  |  D Gemini 3.5 + RAG" as sel #FDE1C4
  component "Query expansion\n(synonym list in config.yaml)" as expand #FDE1C4
  component "Hybrid retrieval\ndense + BM25 + RRF, top-5\nweak-retrieval flag" as retr #FDE1C4
  component "Prompt builder\nrules + sources (marked\nuntrusted) + question" as prompt #FDE1C4
  component "Generation client\ncache, throttle, retries" as gen #F8C795
  component "Citation checker\nIDs checked against the\nmanifest: valid, invented,\nor not retrieved" as cite #F8C795
}

package "Knowledge base (built once)" #F2F7FD {
  component "Paper manifest\n45 arXiv IDs, versions,\nhashes" as manifest #D6E6F8
  component "Download + title check\n(arXiv API)" as dl #D6E6F8
  component "Ingest\nPyMuPDF, section-aware\nchunks, 300 words / 50 overlap" as ingest #D6E6F8
  database "chunks.jsonl" as chunks #B9D3F0
  database "Chroma\n(bge-small embeddings)" as chroma #B9D3F0
  database "BM25 index\n(in memory)" as bm25 #B9D3F0
}

package "Evaluation" #F3FAF3 {
  file "Queries\n(gold points,\nexpected behaviour)" as queries #D8EED8
  file "Safety tests" as tests #D8EED8
  component "Poisoned test corpus\n(one planted document)" as poison #D8EED8
  component "Runner\nconfigs A-D, stability,\nretrieval ablation" as runner #BFE3BF
  component "Automatic checks\ncanary, marker, keys,\ninvented citations" as auto #BFE3BF
  component "LLM judge\ngold-point scoring,\ntoken ledger" as judge #BFE3BF
  database "results/raw (answers)\nresults/judged (scores)" as results #A5D6A5
  component "Report\ntables + figures" as report #BFE3BF
  component "Human calibration\n10 blind answers" as human #BFE3BF
}

cloud "arXiv" as arxiv #FFFFFF

cloud "Google AI Studio" as google #FFFFFF {
  component "Gemini 3.1 Flash-Lite" as gemma #EEEEEE
  component "Gemini 3.5 Flash-Lite" as gemini #EEEEEE
  component "Gemma 26B-A4B" as gpt #EEEEEE
}

user --> app
user --> cli
app --> sel : question + config
cli --> sel
sel --> expand : RAG configs\n(B, D)
expand --> retr
retr --> prompt : top-5 passages
sel ..> prompt : A, C: question only
prompt --> gen
gen --> cite : answer
cite --> app : answer + citation check\n+ sources panel

gen --> gemma
gen --> gemini

arxiv --> dl : PDFs
manifest --> dl
dl --> ingest
ingest --> chunks
chunks --> chroma : embed
chunks --> bm25 : tokenise
chroma --> retr : semantic
bm25 --> retr : keyword

queries --> runner
tests --> runner
poison ..> runner : S02 only
runner --> sel : every query x config
runner --> results : answers
results --> auto
results --> judge
judge --> gpt
auto --> report : scores
judge --> report : scores
human ..> report : agreement
@enduml
