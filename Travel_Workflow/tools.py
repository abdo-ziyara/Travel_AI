import json

def flight_search(origin: str, destination: str):
    """ 
        Handle flight search requests using the flight_search tool.
        example user message: "Find me flights from NYC to LAX next weekend."
        gets origin, destination from the message and uses the flight_search tool to find flights.
        
    """
    print(f"Origin: {origin}, Destination: {destination}")
    print(f"Searching flights from {origin} to {destination}")
    try:
        with open("/Users/pepo_abdo/Desktop/TravelAI/Travel_AI/Travel_Workflow/flights.json", "r") as f:
            flights = json.load(f)
            print(f"Loaded flights data: {flights}")
        return flights
    except FileNotFoundError:
        return []

def accommodation_search(location: str):
    try:
        with open("hotels.json", "r") as f:
            hotels = json.load(f)
        return [h for h in hotels if h.get("location") == location]
    except FileNotFoundError:
        return []

def destination_research(destination: str):
    try:
        with open("attractions.json", "r") as f:
            attractions = json.load(f)
        return [a for a in attractions if a.get("destination") == destination]
    except FileNotFoundError:
        return []

def transport_search(location: str):
    try:
        with open("transports.json", "r") as f:
            transports = json.load(f)
        return [t for t in transports if t.get("location") == location]
    except FileNotFoundError:
        return []

def process_payment(details: str):
    return "Payment processed successfully for your booking."