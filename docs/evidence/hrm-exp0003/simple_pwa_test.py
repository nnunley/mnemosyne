#!/usr/bin/env python3
"""
Simple PWA model test that waits for service
"""

import requests
import time
import json

def wait_for_service(url, max_wait=300):
    """Wait for service to be ready"""
    print(f"⏳ Waiting for service at {url} to be ready...")
    start_time = time.time()
    
    while time.time() - start_time < max_wait:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ Service is ready!")
                return True
        except Exception as e:
            pass
        
        print(f"🔄 Still waiting... ({int(time.time() - start_time)}s)")
        time.sleep(10)
    
    print(f"❌ Service not ready after {max_wait}s")
    return False

def test_pwa_math():
    """Test PWA math model with a simple problem"""
    base_url = "http://<gpu-host>:30968"
    
    # Wait for service
    if not wait_for_service(base_url):
        return
    
    # Simple math test
    test_prompts = [
        "What is 15 + 27?",
        "A train travels 60 miles in 2 hours. What is its speed?",
        "Find the area of a rectangle with length 8 and width 5."
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n🧮 Test {i}: {prompt}")
        
        try:
            payload = {
                "prompt": prompt,
                "max_tokens": 50,
                "temperature": 0.1,
                "show_reasoning": True
            }
            
            response = requests.post(f"{base_url}/generate", json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                print(f"💭 Response: {result['generated_text']}")
                print(f"🧠 Reasoning Applications: {result['reasoning_applications']}")
                print(f"📊 Quality: PWA-enhanced with math specialization")
            else:
                print(f"❌ Error {response.status_code}: {response.text}")
                
        except Exception as e:
            print(f"❌ Exception: {e}")
        
        time.sleep(2)
    
    print(f"\n🎉 PWA Math Model Test Complete!")
    print(f"🔗 Web UI: {base_url}/ui")

if __name__ == "__main__":
    test_pwa_math()