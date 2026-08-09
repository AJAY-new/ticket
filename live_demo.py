from ticket_categorizer import classify_ticket

def main():
    print("Auto Ticket Categorizer -- live demo (type 'quit' to exit)\n")
    while True:
        subject = input("Ticket subject: ").strip()
        if subject.lower() in ("quit", "exit"):
            break
        body = input("Ticket body: ").strip()
        result = classify_ticket(subject, body)
        print(f"\n  Category : {result['predicted_category']}")
        print(f"  Confidence: {result['confidence']*100:.1f}%")
        print(f"  Routing  : {result['final_routing']}")
        print(f"  Priority : {result['priority']}\n")

if __name__ == "__main__":
    main()
