import os
from amadeus import Client, ResponseError
from dotenv import load_dotenv

# Load environment variables (force reload to catch latest changes)
load_dotenv(override=True)

# Retrieve keys from environment
api_key = os.getenv("AMADEUS_API_KEY")
api_secret = os.getenv("AMADEUS_API_SECRET")

print("-" * 40)
print("AMADEUS CONNECTION DIAGNOSTIC")
print("-" * 40)

# Check if keys exist
if not api_key or not api_secret:
    print("❌ ERROR: Keys are MISSING.")
    print(f"   API Key found? {'Yes' if api_key else 'No'}")
    print(f"   Secret found?  {'Yes' if api_secret else 'No'}")
    print("   Action: Check your .env file or PowerShell variables.")
    exit()

print(f"🔑 Using Key:    {api_key[:4]}...{api_key[-4:]}")
print(f"🔑 Using Secret: {api_secret[:2]}...{api_secret[-2:]}")
print("📡 Connecting to Amadeus TEST environment...")

try:
    # Initialize Client - forcing 'test' environment
    amadeus = Client(
        client_id=api_key,
        client_secret=api_secret,
        hostname='test' 
    )

    # Attempt a simple flight search (SYD to BKK is a standard test route)
    response = amadeus.shopping.flight_offers_search.get(
        originLocationCode='SYD',
        destinationLocationCode='BKK',
        departureDate='2025-12-25',
        adults=1
    )

    print("✅ SUCCESS! Connection established.")
    print(f"   Found {len(response.data)} flights.")
    print("   Your keys are VALID.")

except ResponseError as error:
    print(f"❌ AUTH FAILED: {error}")
    print("\nTroubleshooting Tips:")
    print("1. [401 invalid_client]: Your Key/Secret are wrong OR from the wrong environment (Prod vs Test).")
    print("2. [403 forbidden]: You need to enable 'Flight Offers Search' in 'My Apps' on Amadeus.")
    
except Exception as e:
    print(f"❌ SCRIPT ERROR: {e}")