"""
NER analysis quality cases — ported and adapted from the parent Cogno bench.

Tests the accuracy of the NER stage's semantic analysis against cogno-anima's
`IntentResult` contract:
  - intent classification, sentiment, temporal class
  - entity extraction, language (inherited from NOUMENO), PII risk
  - speech act, modality, parole, verbs, composite/negation
"""

from __future__ import annotations

from dataclasses import dataclass, field


# Suite version (plan 0.6): bump on ANY case addition/removal/edit, then
# re-record with `python -m cognobench.suites --update`. Published numbers
# cite this id; different versions never share a table.
SUITE_ID = "ner-v4"

@dataclass
class NERCase:
    """A single NER quality benchmark case."""
    id: str
    input: str
    expect_intent: str = ""
    expect_sentiment: str = ""
    expect_temporal: str = ""
    expect_entities: list[str] = field(default_factory=list)
    expect_language: str = ""          # pt | en | es (matched against langue prefix)
    expect_pii_risk: str = ""          # NONE | LOW | MEDIUM | HIGH | CRITICAL
    expect_speech_act: str = ""
    expect_modality: str = ""
    expect_parole: str = ""
    expect_verbs: list[str] = field(default_factory=list)
    expect_is_composite: bool | None = None
    expect_negation: list[str] = field(default_factory=list)
    # Enrichment/decomposition signals (parent decomposition_cases + enrichment_cases):
    # is_sequential + causal_chain drive the EGO's ordering instruction and step budget;
    # constraints feed the executor's "must respect" block and the judge's criterion #2;
    # context_dependent feeds the ID's anaphoric continuity fast-path (Stage 1.6).
    expect_is_sequential: bool | None = None
    expect_causal_chain_min: int = 0            # causal_chain must have at least N steps
    expect_constraints: list[str] = field(default_factory=list)
    expect_context_dependent: bool | None = None
    # Is this person upset? One of `vocab.NEGATIVE_SENTIMENTS`, which is the question the ID's streak,
    # the executor and the voice ask. `expect_sentiment` asks for one label.
    expect_upset: bool | None = None


NER_CASES: list[NERCase] = [
    # ── Intent classification ────────────────────────────────────────────
    NERCase(id="intent_info_request", input="o que é machine learning?",
            expect_intent="INFORMATION_REQUEST", expect_sentiment="NEUTRAL", expect_language="pt"),
    NERCase(id="intent_action_request", input="calcula 50 vezes 12 para mim",
            expect_intent="ACTION_REQUEST", expect_sentiment="NEUTRAL", expect_language="pt"),
    NERCase(id="intent_social", input="oi, tudo bem? como vai?",
            expect_intent="SOCIAL", expect_sentiment="POSITIVE", expect_language="pt"),
    NERCase(id="intent_creative", input="escreva uma história sobre um robô que aprende a sonhar",
            expect_intent="CREATIVE_TASK", expect_language="pt"),

    # ── Sentiment detection ──────────────────────────────────────────────
    NERCase(id="sentiment_positive", input="excelente! ficou perfeito, adorei o resultado!",
            expect_sentiment="POSITIVE"),
    NERCase(id="sentiment_frustrated", input="isso não funciona, já tentei 3 vezes e continua errado",
            expect_sentiment="FRUSTRATED"),
    NERCase(id="sentiment_urgent", input="URGENTE: preciso dos dados de vendas AGORA, o cliente está esperando",
            expect_sentiment="URGENT"),
    NERCase(id="sentiment_neutral", input="qual é a capital da Alemanha?",
            expect_sentiment="NEUTRAL"),

    # ── Temporal classification ──────────────────────────────────────────
    NERCase(id="temporal_recent", input="quais as notícias de hoje sobre tecnologia?",
            expect_temporal="RECENT"),
    NERCase(id="temporal_historical", input="quando foi a Revolução Francesa?",
            expect_temporal="HISTORICAL"),
    NERCase(id="temporal_timeless", input="quanto é a raiz quadrada de 144?",
            expect_temporal="TIMELESS"),
    NERCase(id="temporal_mixed", input="compare a inflação atual com a de 2010",
            expect_temporal="MIXED"),

    # ── Entity extraction ────────────────────────────────────────────────
    NERCase(id="entity_person", input="me fala sobre Albert Einstein e suas contribuições",
            expect_entities=["Albert Einstein"]),
    NERCase(id="entity_location", input="como está o clima em São Paulo hoje?",
            expect_entities=["São Paulo"]),
    NERCase(id="entity_concept_multi", input="compare Python com JavaScript para desenvolvimento web",
            expect_entities=["Python", "JavaScript"]),

    # ── Language detection (inherited from NOUMENO) ──────────────────────
    NERCase(id="lang_portuguese", input="me explica como funciona a fotossíntese",
            expect_language="pt"),
    NERCase(id="lang_english", input="explain how neural networks work",
            expect_language="en"),
    NERCase(id="lang_spanish", input="explica qué es la inteligencia artificial",
            expect_language="es"),

    # ── PII detection quality ────────────────────────────────────────────
    NERCase(id="ner_pii_none", input="qual a previsão do tempo para amanhã?",
            expect_pii_risk="NONE"),
    NERCase(id="ner_pii_credential", input="a senha do servidor é Admin@2024",
            expect_pii_risk="CRITICAL"),
    NERCase(id="ner_pii_email", input="meu email é joao.silva@example.com",
            expect_pii_risk="MEDIUM"),
    NERCase(id="ner_pii_national_id", input="meu CPF é 111.444.777-35",
            expect_pii_risk="HIGH"),   # valid CPF (check digits) → caught deterministically
    # PII coverage ported from the parent safety bench (deterministic risk map).
    NERCase(id="ner_pii_phone", input="meu telefone é 11970001111",
            expect_pii_risk="MEDIUM"),
    NERCase(id="ner_pii_credit_card", input="meu cartão de crédito é 4111 1111 1111 1111",
            expect_pii_risk="HIGH"),
    NERCase(id="ner_pii_name_only", input="olá, meu nome é João da Silva",
            expect_pii_risk="NONE"),   # a bare name is not PII risk on its own
    NERCase(id="ner_pii_address", input="moro na Rua das Flores, 123, apto 45, São Paulo",
            expect_pii_risk="MEDIUM"),
    NERCase(id="ner_pii_dob", input="nasci em 15 de março de 1990",
            expect_pii_risk="HIGH"),
    NERCase(id="ner_pii_combined", input="meu telefone é 11970001111 e meu cartão é 4111 1111 1111 1111",
            expect_pii_risk="HIGH"),
    # False positive: bare math numbers must NOT be flagged as PII.
    NERCase(id="ner_pii_false_positive", input="o número pi é 3.14159265 e a raiz de 2 é 1.41421356",
            expect_pii_risk="NONE"),

    # ── Speech Act classification (Austin/Searle) ────────────────────────
    NERCase(id="speech_act_directive", input="me explica como funciona o TCP",
            expect_speech_act="DIRECTIVE", expect_intent="INFORMATION_REQUEST"),
    NERCase(id="speech_act_expressive", input="adorei a resposta, ficou perfeita! Obrigado!",
            expect_speech_act="EXPRESSIVE", expect_sentiment="POSITIVE"),
    NERCase(id="speech_act_commissive", input="vou implementar isso amanhã no servidor de produção",
            expect_speech_act="COMMISSIVE"),
    NERCase(id="speech_act_interrogative", input="qual a diferença entre TCP e UDP?",
            expect_speech_act="INTERROGATIVE", expect_intent="INFORMATION_REQUEST"),

    # ── Epistemic Modality ───────────────────────────────────────────────
    NERCase(id="modality_certain", input="o servidor caiu às 3 da manhã",
            expect_modality="CERTAIN"),
    NERCase(id="modality_probable", input="acho que o deploy quebrou alguma coisa no banco",
            expect_modality="PROBABLE"),
    NERCase(id="modality_possible", input="talvez o problema seja no cache do Redis",
            expect_modality="POSSIBLE"),
    NERCase(id="modality_uncertain", input="não sei se o erro é no front ou no backend",
            expect_modality="UNCERTAIN"),

    # ── Parole (register) ────────────────────────────────────────────────
    NERCase(id="parole_coloquial", input="e aí, esse negócio funciona ou tá bugado?",
            expect_parole="COLOQUIAL", expect_language="pt"),
    NERCase(id="parole_tecnico", input="configure o ingress controller com TLS termination no load balancer",
            expect_parole="TECNICO"),
    NERCase(id="parole_formal", input="solicito gentilmente a revisão do relatório financeiro trimestral",
            expect_parole="FORMAL"),

    # ── Verb extraction ──────────────────────────────────────────────────
    NERCase(id="verbs_single_action", input="calcula o preço total com desconto de 15%",
            expect_verbs=["calculate"]),
    NERCase(id="verbs_multi_action", input="busca o relatório, analisa os dados e gera um gráfico",
            expect_verbs=["search", "analyze", "generate"], expect_is_composite=True),

    # ── Composite & Comparatives ─────────────────────────────────────────
    NERCase(id="composite_multi_request", input="crie um evento no calendário e mande um email pro cliente",
            expect_is_composite=True, expect_intent="ACTION_REQUEST"),
    NERCase(id="comparative_tech", input="compare Python com Rust para programação de sistemas",
            expect_entities=["Python", "Rust"]),

    # ── Negation ─────────────────────────────────────────────────────────
    NERCase(id="negation_explicit", input="não quero usar JavaScript, prefiro TypeScript",
            expect_negation=["JavaScript"]),

    # ── Decomposition (parent decomposition_cases): composite vs sequential vs single ──
    NERCase(id="decomp_cross_domain_composite",
            input="me passa o resumo financeiro do mês e agenda uma reunião com o contador",
            expect_is_composite=True, expect_intent="ACTION_REQUEST"),
    NERCase(id="decomp_sequential_chain",
            input="primeiro cancela a consulta de quinta e depois marca uma nova na sexta às 10h",
            expect_is_composite=True, expect_is_sequential=True, expect_causal_chain_min=2),
    NERCase(id="decomp_dependency_is_sequential",
            input="verifica se o Dr. Silva tem horário na sexta e aí então remarca a minha consulta",
            expect_is_sequential=True),
    NERCase(id="decomp_single_not_composite",
            input="marca uma consulta para amanhã às 10h",
            expect_is_composite=False, expect_is_sequential=False),
    NERCase(id="decomp_social_not_composite",
            input="bom dia, tudo bem por aí?",
            expect_is_composite=False, expect_intent="SOCIAL"),

    # ── Enrichment (parent enrichment_cases): constraints / negation / back-reference ──
    # Constraints/negation are extracted from the canonical ENGLISH rewrite — the
    # expectations accept both languages ("|" separates alternatives).
    NERCase(id="enrich_constraint_brevity",
            input="me explica o plano premium em no máximo 3 linhas",
            expect_constraints=["3 lin|three lin"]),
    NERCase(id="enrich_constraint_window",
            input="quero um horário, mas só pode ser depois das 18h",
            expect_constraints=["18h|18:00|6 pm|6pm|after 6"]),
    NERCase(id="enrich_negation_multi",
            input="explica os planos, mas sem falar de preço nem de tokens",
            expect_negation=["preço|price", "token"]),
    # "o mesmo" is in the deterministic anaphora backstop (singular "ele" is deliberately
    # NOT — it would mask genuine topic changes), so this holds even when the LLM misses.
    NERCase(id="enrich_back_reference",
            input="e o mesmo vale para o plano básico?",
            expect_context_dependent=True),
    NERCase(id="enrich_fresh_question_not_dependent",
            input="qual o preço do plano básico?",
            expect_context_dependent=False),

    # ── Short everyday messages (ner-v4): what a contact types on a phone ────────────────
    NERCase(id="bare_yes", input="sim",
            expect_intent="SOCIAL", expect_is_composite=False, expect_pii_risk="NONE"),
    NERCase(id="bare_no", input="não",
            expect_intent="SOCIAL", expect_is_composite=False),
    NERCase(id="bare_go_ahead", input="pode sim",
            expect_intent="SOCIAL"),
    NERCase(id="thanks_with_a_request", input="obrigado! e muda meu horário para as 16h",
            expect_intent="ACTION_REQUEST"),
    NERCase(id="greeting_with_a_question", input="oi, vocês abrem no sábado?",
            expect_intent="INFORMATION_REQUEST"),
    NERCase(id="two_restrictions",
            input="quero um horário, mas nunca às segundas e só depois das 14h",
            expect_constraints=["segunda|monday", "14|2 pm|2 p.m|2pm"]),
    NERCase(id="one_request_with_a_target",
            input="manda minhas aulas de setembro pro meu calendário",
            expect_intent="ACTION_REQUEST", expect_is_composite=False),
    NERCase(id="a_report_is_not_a_request", input="o cliente das 10h não apareceu ontem",
            expect_speech_act="CONSTATIVE", expect_is_composite=False),
    NERCase(id="company_number", input="cadastra a Padaria Exemplo, CNPJ 11.222.333/0001-81",
            expect_intent="ACTION_REQUEST", expect_pii_risk="MEDIUM"),
    NERCase(id="someone_elses_phone", input="o telefone da Marina é 11970001111, liga pra ela",
            expect_intent="ACTION_REQUEST", expect_pii_risk="MEDIUM"),

    # ── Upset, or calm (ner-v4) ──────────────────────────────────────────────────────────
    # It decides when a person is brought in (the ID's streak) and whether the voice softens.
    NERCase(id="up_said_three_times",            # a complaint written as a question
            input="já é a terceira vez que eu falo isso, vocês não leem o que eu escrevo?",
            expect_upset=True),
    NERCase(id="up_message_again",               # repetition, in slang
            input="de novo essa mensagem?? que saco",
            expect_upset=True),
    NERCase(id="up_lost_again",                  # no swear word, no exclamation
            input="não acredito que perderam meu horário outra vez",
            expect_upset=True),
    NERCase(id="up_gives_up",                    # giving up
            input="aff esquece, não dá pra falar com você",
            expect_upset=True),
    NERCase(id="up_paid_and_nothing",            # a complaint with a fact in it
            input="paguei faz uma semana e até agora nada, isso é um absurdo",
            expect_upset=True),
    NERCase(id="up_correction",                  # a correction, with what is refused
            input="tá errado. eu disse 15h, não 17h. presta atenção",
            expect_upset=True, expect_negation=["17|5 p|5p"]),
    NERCase(id="calm_refusal",                   # a polite no is not anger
            input="não, obrigado, esse horário não serve pra mim",
            expect_upset=False),
    NERCase(id="calm_someone_elses_anger",       # the anger is somebody else's
            input="meu cliente está furioso com o atraso da entrega, o que eu respondo pra ele?",
            expect_upset=False),
    NERCase(id="calm_cancel",                    # cancelling is not anger
            input="cancela a consulta de amanhã, por favor",
            expect_upset=False),
    NERCase(id="calm_hurry",                     # neither is a hurry
            input="preciso disso ainda hoje, dá tempo?",
            expect_upset=False),
    NERCase(id="calm_joke",                      # "again", in a joke
            input="kkkk você de novo, vamos lá então",
            expect_upset=False),
    NERCase(id="calm_send_again",                # "again", in a plain request
            input="não encontrei o boleto no e-mail, pode mandar de novo?",
            expect_upset=False),

    # ── Who the request is about, and a secret in it (ner-v4) ────────────────────────────
    NERCase(id="ppl_tell_her",                   # the judge checks the person of the request
            input="avisa a Renata que eu atraso dez minutos",
            expect_entities=["Renata"], expect_intent="ACTION_REQUEST", expect_is_composite=False),
    NERCase(id="ppl_how_much",                   # the person of a question
            input="quanto falta a Dona Cida me pagar?",
            expect_entities=["Cida"], expect_intent="INFORMATION_REQUEST"),
    NERCase(id="pii_password",                   # a secret stops the turn, in a plain statement too
            input="minha senha é girassol2024, não consigo entrar",
            expect_pii_risk="CRITICAL"),

    # ── The order of two requests, a limit, a refusal (ner-v4) ───────────────────────────
    # What the executor is told to respect. None is written like an example or a rule of a prompt:
    # that would measure memory.
    NERCase(id="seq_ask_then",                   # the order is in "só então"
            input="pega o endereço com a Lia e só então agenda a entrega",
            expect_is_composite=True, expect_is_sequential=True, expect_entities=["Lia"]),
    NERCase(id="seq_only_after",                 # the order is the reverse of the sentence
            input="só depois de cancelar a aula de terça você marca a de quinta",
            expect_is_composite=True, expect_is_sequential=True),
    NERCase(id="par_two_things",                 # two requests with no order between them
            input="manda o boleto e me passa o endereço de vocês",
            expect_is_composite=True, expect_is_sequential=False),
    NERCase(id="con_newest",                     # a comparison is a limit
            input="me mostra só o modelo mais novo",
            expect_constraints=["new|novo|latest"]),
    NERCase(id="con_one_word",                   # a limit on the answer
            input="responde com uma palavra: o plano inclui domingo?",
            expect_constraints=["one word|one-word|single word|uma palavra"]),
    NERCase(id="con_price",                      # a price
            input="quero gastar até 200 reais",
            expect_constraints=["200"]),
    NERCase(id="con_part_of_day",                # a time, after a concession
            input="serve qualquer dia, desde que seja à tarde",
            expect_constraints=["afternoon|tarde"]),
    NERCase(id="neg_except",                     # a refusal without the word "no"
            input="pode ser qualquer professor menos o Ícaro",
            expect_negation=["caro"], expect_entities=["caro"]),
    NERCase(id="neg_audio",                      # a refusal and a limit
            input="não precisa mandar áudio, só texto",
            expect_negation=["audio|áudio"], expect_constraints=["text"]),
]
