"""Schéma Pydantic du chunk — HybridSearch Lab.

Formalise le contrat de données entre le chunking et l'indexation : un Chunk valide
garantit texte non vide, offsets cohérents, métadonnées du corpus BCT et
invariants croisés (circulaire_num == numero, année de date == année du
numéro, token_count == proxy mots du texte). L'indexation chargera les chunks
via `Chunk.model_validate(...)` avant embedding/indexation.

`chunk_id` reste l'identifiant métier déterministe du chunker
(ex. bct_2021_05_p012_c001) ; la propriété `id` en est l'alias court.
Le point Qdrant dérivera son UUID de ce chunk_id et stockera
`qdrant_payload()` (aligné sur le payload Qdrant).
"""

from __future__ import annotations

from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DOC_ID_PATTERN = r"^[a-z0-9_]+$"
NUMERO_PATTERN = r"^\d{4}-\d{2}$"
ARTICLE_PATTERN = r"^\d+(?:\s(?:bis|ter))?$"


class Chunk(BaseModel):
    """Un chunk de document BCT : texte + métadonnées de traçabilité."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)  # proxy mots du chunker
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)
    article_num: str | None = Field(default=None, pattern=ARTICLE_PATTERN)
    title: str = ""
    type: str = Field(min_length=1)
    numero: str | None = Field(default=None, pattern=NUMERO_PATTERN)
    circulaire_num: str | None = Field(default=None, pattern=NUMERO_PATTERN)
    date_publication: date | None = None
    theme: str = "autre"
    langue: str = Field(default="fr", pattern=r"^[a-z]{2,3}$")
    file: str = Field(pattern=r"\.pdf$")

    @property
    def id(self) -> str:
        """Alias court de chunk_id (vocabulaire court « id »)."""
        return self.chunk_id

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if not self.text.strip():
            raise ValueError("text vide")
        if self.char_end <= self.char_start:
            raise ValueError("char_end doit être > char_start")
        if len(self.text.split()) != self.token_count:
            raise ValueError(
                "token_count doit égaler le nombre de mots du texte (proxy chunker)"
            )
        if self.circulaire_num is not None and self.circulaire_num != self.numero:
            raise ValueError("circulaire_num doit égaler numero")
        if self.numero is not None and self.date_publication is not None:
            if self.date_publication.year != int(self.numero.split("-")[0]):
                raise ValueError("année de date_publication incohérente avec numero")
        return self

    def qdrant_payload(self) -> dict[str, object]:
        """Payload Qdrant (+ traçabilité chunker).

        Le vecteur dense et l'UUID du point sont ajoutés par l'indexation ;
        ce payload est la partie visualisable dans le dashboard Qdrant.
        """
        return {
            "text": self.text,
            "doc_id": self.doc_id,
            "title": self.title,
            "page": self.page,
            "circulaire_num": self.circulaire_num,
            "article_num": self.article_num,
            "chunk_index": self.chunk_index,
            "chunk_id": self.chunk_id,
            "numero": self.numero,
            "type": self.type,
            "date_publication": (
                self.date_publication.isoformat()
                if self.date_publication is not None
                else None
            ),
            "theme": self.theme,
            "langue": self.langue,
            "file": self.file,
            "token_count": self.token_count,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }
