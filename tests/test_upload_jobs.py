"""Background upload workflow tests for interconnected CSV datasets."""

import io

from fastapi.testclient import TestClient

from app.api.main import app


def test_five_interconnected_csv_upload_job():
    customers = "customer_id,name\nC1,Alice\nC2,Bob\nC3,Carol\n"
    products = "product_id,name,price\nP1,Widget,10\nP2,Gadget,20\n"
    orders = "order_id,customer_id,order_date,total\nO1,C1,2024-01-01,30\nO2,C2,2024-01-02,20\nO3,C1,2024-02-01,10\n"
    order_items = "order_item_id,order_id,product_id,quantity\nI1,O1,P1,1\nI2,O1,P2,1\nI3,O2,P2,1\n"
    payments = "payment_id,order_id,amount,payment_date\nM1,O1,30,2024-01-01\nM2,O2,20,2024-01-02\nM3,O3,10,2024-02-01\n"

    files = [
        ("files", ("customers.csv", io.BytesIO(customers.encode()), "text/csv")),
        ("files", ("products.csv", io.BytesIO(products.encode()), "text/csv")),
        ("files", ("orders.csv", io.BytesIO(orders.encode()), "text/csv")),
        ("files", ("order_items.csv", io.BytesIO(order_items.encode()), "text/csv")),
        ("files", ("payments.csv", io.BytesIO(payments.encode()), "text/csv")),
    ]

    with TestClient(app) as client:
        client.post("/reset")
        response = client.post("/upload", files=files)
        assert response.status_code == 202
        job = response.json()

        status = client.get(job["status_url"])
        assert status.status_code == 200
        assert status.json()["status"] == "completed"

        result = client.get(job["result_url"])
        assert result.status_code == 200
        payload = result.json()
        assert set(payload["tables"]) == {"customers", "products", "orders", "order_items", "payments"}

        relationships = payload["relationships"]
        relationship_pairs = {
            (item["from_table"], item["to_table"])
            for item in relationships
            if item["status"] == "confirmed"
        }
        assert ("orders", "customers") in relationship_pairs
        assert ("order_items", "orders") in relationship_pairs
        assert ("order_items", "products") in relationship_pairs
        assert ("payments", "orders") in relationship_pairs

        client.post("/reset")


def test_upload_rejects_unsupported_format():
    with TestClient(app) as client:
        response = client.post(
            "/upload",
            files={"file": ("notes.txt", io.BytesIO(b"not csv"), "text/plain")},
        )
        assert response.status_code == 415
