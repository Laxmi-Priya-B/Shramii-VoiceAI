"""Mock FAQ and repair price list knowledge base for local RAG."""

from langchain_core.documents import Document

KNOWLEDGE_BASE_DOCS: list[Document] = [
    Document(
        page_content=(
            "Standard inspection and visiting charge is Rs. 299 per appliance visit. "
            "If the customer proceeds with the repair, Rs. 299 is adjusted in the final bill. "
            "Keywords: inspection fee, visiting charge, visit cost, checkup fee, kitna lagega visit, चार्ज."
        ),
        metadata={"doc_id": "price_visit_fee", "category": "pricing", "appliance": "general", "price_inr": 299},
    ),
    Document(
        page_content=(
            "Air conditioner (AC) general servicing and cleaning costs Rs. 599 for split AC "
            "and Rs. 499 for window AC. AC gas refilling costs Rs. 2,500 including pressure check. "
            "Keywords: ac service, ac cleaning, ac gas refill, split ac, window ac, एसी सर्विस, गैस रिफिल."
        ),
        metadata={"doc_id": "price_ac", "category": "pricing", "appliance": "air_conditioner"},
    ),
    Document(
        page_content=(
            "Refrigerator door gasket (seal) replacement costs Rs. 850. "
            "Refrigerator thermostat replacement costs Rs. 1,200. "
            "Note: Refrigerator compressor replacement pricing requires in-person inspection and is not listed. "
            "Keywords: fridge seal, door gasket, thermostat, refrigerator repair, फ्रिज."
        ),
        metadata={"doc_id": "price_fridge", "category": "pricing", "appliance": "refrigerator"},
    ),
    Document(
        page_content=(
            "Washing machine drain pump cleaning costs Rs. 450. "
            "Washing machine door lock switch replacement costs Rs. 950. "
            "Keywords: washing machine, drain pump, door lock, washer repair, वॉशिंग मशीन."
        ),
        metadata={"doc_id": "price_washer", "category": "pricing", "appliance": "washing_machine"},
    ),
    Document(
        page_content=(
            "Water purifier (RO) basic sediment and carbon filter replacement costs Rs. 1,450. "
            "Keywords: water purifier, ro filter, ro service, प्यूरीफायर, आरओ."
        ),
        metadata={"doc_id": "price_ro", "category": "pricing", "appliance": "water_purifier"},
    ),
    Document(
        page_content=(
            "Rescheduling policy: Visits can be rescheduled free of charge up to 2 hours before the slot. "
            "Working hours are 9:00 AM to 6:30 PM IST, Monday through Sunday. "
            "Keywords: reschedule policy, free reschedule, timing, working hours, समय, रीशेड्यूल."
        ),
        metadata={"doc_id": "faq_reschedule", "category": "faq", "appliance": "general"},
    ),
    Document(
        page_content=(
            "Warranty policy: All spare parts replaced by our technicians carry a 90-day warranty. "
            "Service workmanship carries a 30-day warranty. "
            "Keywords: warranty, guarantee, spare parts warranty, वारंटी."
        ),
        metadata={"doc_id": "faq_warranty", "category": "faq", "appliance": "general"},
    ),
    Document(
        page_content=(
            "Payment methods: Customers can pay via UPI, debit/credit card, or cash after service completion. "
            "Keywords: payment, upi, cash, card, pay, भुगतान, पेमेंट."
        ),
        metadata={"doc_id": "faq_payment", "category": "faq", "appliance": "general"},
    ),
]
