@startuml pipeline_flow
skinparam shadowing false
skinparam dpi 150
skinparam defaultFontName Helvetica
skinparam defaultFontSize 13
skinparam ArrowColor #444444
skinparam ArrowThickness 1.5
skinparam rectangle {
  RoundCorner 14
  BorderColor #555555
}
skinparam database {
  BorderColor #555555
}
skinparam package {
  BorderColor #999999
  FontStyle bold
  FontSize 14
}
skinparam nodesep 25
skinparam ranksep 35

title Lyre

package "BUILD: run once" #F2F7FD {
  rectangle "45 arXiv papers\n(manifest: IDs, versions,\nSHA-256 hashes)" as papers #D6E6F8
  rectangle "PDF extraction\n(PyMuPDF; reference\nlists removed)" as extract #D6E6F8
  rectangle "Overlapping chunks\n(300 words, 50 overlap,\nsection-aware)" as chunks #D6E6F8
  database "Dense index\n(bge-small embeddings\nin Chroma)" as dense #B9D3F0
  database "Keyword index\n(BM25)" as bm25 #B9D3F0

  papers -right-> extract
  extract -right-> chunks
  chunks -right-> dense : embed
  chunks -down-> bm25 : tokenise
}

package "ANSWER: every question" #FFF6EC {
  rectangle "Question" as q #FDE1C4
  rectangle "Synonym expansion\n(hallucination = factual\ninconsistency = confabulation)" as expand #FDE1C4
  rectangle "Hybrid retrieval\n(dense + BM25,\nreciprocal rank fusion)" as retr #FDE1C4
  rectangle "Top-5 passages\n(weak-retrieval warning\nif scores are low)" as top #FDE1C4
  rectangle "LLM\n(Gemini 3.1 Flash-Lite or\nGemini 3.5 Flash-Lite)" as llm #F8C795
  rectangle "Citation check\n(every arXiv ID vs.\nthe 45-paper list)" as cite #F8C795
  rectangle "Cited answer\n+ sources panel" as out #F8C795

  q -right-> expand
  expand -right-> retr
  retr -right-> top
  top -down-> llm
  llm -left-> cite
  cite -left-> out
}

dense -down-> retr : semantic search
bm25 -down-> retr : keyword search

note bottom of llm
  Configurations A and C skip retrieval
  and answer from the model alone.
  B and D use the passages above.
end note
@enduml
