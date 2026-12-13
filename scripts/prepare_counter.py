from nonprofit_counter.infrai_gateway import InfraiGateway
from nonprofit_counter.nonprofit_qa import COLLECTION, EMBEDDING_DIMENSION, gateway_from_environment


def main() -> None:
    client: InfraiGateway = gateway_from_environment()
    try:
        client.create_collection(COLLECTION, EMBEDDING_DIMENSION)
        print(f"Collection ready: {COLLECTION}")
    finally:
        client.close()


if __name__ == "__main__":
    main()

