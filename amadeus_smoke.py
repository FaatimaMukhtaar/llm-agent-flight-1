import os
from amadeus import Client, ResponseError

def main():
    print("AMADEUS_CLIENT_ID:", os.getenv("AMADEUS_CLIENT_ID"))
    print("AMADEUS_CLIENT_SECRET set:", bool(os.getenv("AMADEUS_CLIENT_SECRET")))
    print("AMADEUS_HOSTNAME:", os.getenv("AMADEUS_HOSTNAME"))

    client = Client(
        client_id=os.getenv("AMADEUS_CLIENT_ID"),
        client_secret=os.getenv("AMADEUS_CLIENT_SECRET"),
        hostname=os.getenv("AMADEUS_HOSTNAME", "test"),
    )

    try:
        # Simple, very standard one-way test search.
        response = client.shopping.flight_offers_search.get(
            originLocationCode="YUL",
            destinationLocationCode="YVR",
            departureDate="2025-12-25",
            adults=1,
            currencyCode="CAD",
            max=5,
        )
        print("Status code:", response.status_code)
        print("Number of offers:", len(response.data))
        if response.data:
            # Print first offer price + route summary
            first = response.data[0]
            print("First offer price:", first["price"]["total"], first["price"]["currency"])
    except ResponseError as e:
        print("ResponseError from Amadeus:", e)
    except Exception as e:
        print("Unexpected error:", repr(e))

if __name__ == "__main__":
    main()
