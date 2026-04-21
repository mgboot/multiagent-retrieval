from multiagent_retrieval.categories import (
    CATEGORY_CONFIGS,
    Category,
    categories_menu,
)


def test_every_category_has_a_config():
    for cat in Category:
        assert cat in CATEGORY_CONFIGS, f"Missing config for {cat}"
        cfg = CATEGORY_CONFIGS[cat]
        assert cfg.category is cat
        assert cfg.description
        assert cfg.mode in ("semantic", "simple", "facets_only", "skip")
        if cfg.mode in ("semantic", "simple"):
            assert cfg.top_k > 0, f"{cat} needs top_k > 0 for mode {cfg.mode}"
        if cfg.use_semantic_ranker:
            assert cfg.mode == "semantic", (
                f"{cat} has semantic ranker but mode is {cfg.mode}"
            )


def test_categories_menu_lists_all_categories():
    menu = categories_menu()
    for cat in Category:
        assert cat.value in menu


def test_change_impact_uses_high_recall_simple_search():
    cfg = CATEGORY_CONFIGS[Category.CHANGE_IMPACT_ANALYSIS]
    assert cfg.mode == "simple"
    assert cfg.top_k >= 50, "change_impact_analysis should be a high-recall scan"
    assert cfg.use_semantic_ranker is False


def test_ownership_discovery_is_focused_simple_lookup():
    cfg = CATEGORY_CONFIGS[Category.OWNERSHIP_DISCOVERY]
    assert cfg.mode == "simple"
    assert cfg.top_k <= 10
