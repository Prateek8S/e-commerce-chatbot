from semantic_router import Route
from semantic_router.routers import SemanticRouter
from semantic_router.encoders import HuggingFaceEncoder

encoder = HuggingFaceEncoder(
    name="BAAI/bge-large-en-v1.5"
)

faq_route = Route(
    name='faq',
    score_threshold=0.45,
    utterances=[
        "What is the return policy of the defective products?",
        "Do I get discount with the HDFC credit card?",
        "How can I track my order?",
        "What payment methods are accepted?",
        "How long does it take to process a refund?",
        "What is your policy on damaged items?",
        "What happens if I receive a broken product?",
        "Can I return a faulty item?",
        "What do I do if my order arrives damaged?",
        "How do I get a replacement for a defective product?",
        "What is the warranty policy?",
        "How do I contact support for a wrong item delivered?",
    ]
)

sql_route = Route(
    name='sql',
    score_threshold=0.45,
    utterances=[
        "I want to buy nike shoes that have at least 50% discount.",
        "Are there any shoes under Rs. 3000?",
        "Do you have formal shoes in size 9?",
        "Are there any Puma shoes on sale?",
        "What is the price of puma running shoes?",
        "Show me pink Puma shoes between Rs. 5000 and Rs. 10000.",
        "Find me running shoes in a specific price range.",
        "I want shoes of a particular color and brand.",
        "List shoes available in size 8 under Rs. 5000.",
        "Which Nike shoes are available in red color?",
    ]
)

## Create a semantic router
router = SemanticRouter(routes=[faq_route, sql_route], encoder=encoder, auto_sync="local")


if __name__ == "__main__":
    print(router("What is your policy on damaged items?").name)
    print(router("Pink Puma shoes in price range 5000 to 1000").name)
