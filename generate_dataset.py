import json
import random

# ========================================
# TEMPLATES
# ========================================

# 0: Vulnerable (SQL Injection, XSS, Hardcoded Secrets, etc)
vulnerable_templates = [
    # Template, Description
    ("query = 'SELECT * FROM {} WHERE id=' + {}", "SQL Injection via concatenation"),
    ("cursor.execute(f'SELECT * FROM {} WHERE name={{}}')", "SQL Injection via f-string"),
    ("os.system('rm -rf ' + {})", "Command Injection"),
    ("app.route('/login').post(lambda r: eval(r.body))", "Remote Code Execution via eval"),
    ("password = '{}'", "Hardcoded password"),
    ("api_key = '{}'", "Hardcoded API key"),
    ("return HTML(f'<h1>Hello {{}}</h1>')", "XSS via f-string in HTML"),
    ("pickle.loads({})", "Insecure deserialization"),
    ("subprocess.call('grep ' + {}, shell=True)", "Command Injection via shell=True"),
    ("open({}, 'wb').write(user_input)", "Path Traversal / Arbitrary File Write"), 
    ("query = 'INSERT INTO {} VALUES (' + {} + ')'", "SQL Injection INSRET"),
    ("jwt.decode(token, verify=False)", "Insecure JWT decoding"),
    ("requests.get({}, verify=False)", "SSL Verification Disabled"),
    ("hashlib.md5({}.encode()).hexdigest()", "Weak Hashing Algorithm (MD5)"),
    ("cipher = DES.new(key, DES.MODE_ECB)", "Weak Encryption (DES/ECB)")
]

# 1: Safe (Parameterized, Sanitized, Env Vars)
safe_templates = [
    ("cursor.execute('SELECT * FROM {} WHERE id = ?', ({},))", "Parameterized SQL query"),
    ("cursor.execute('SELECT * FROM {} WHERE name = %s', ({},))", "Parameterized SQL query (psycopg2 style)"),
    ("subprocess.run(['grep', {}], check=True)", "Safe subprocess usage"),
    ("password = os.getenv('DB_PASSWORD')", "Password from environment variable"),
    ("api_key = os.environ.get('API_KEY')", "API Key from environment variable"),
    ("return escape(f'<h1>Hello {{}}</h1>')", "Escaped HTML output"),
    ("json.loads({})", "Safe JSON deserialization"),
    ("subprocess.call(['ls', {}])", "Safe subproccess without shell=True"),
    ("safe_filename = os.path.basename({})", "Path sanitization"),
    ("stmt = select({}).where({}.c.id == {})", "SQLAlchemy ORM usage"),
    ("jwt.decode(token, key, algorithms=['HS256'])", "Secure JWT decoding"),
    ("requests.get({}, timeout=10)", "Requests with timeout"),
    ("hashlib.sha256({}.encode()).hexdigest()", "Strong Hashing (SHA256)"),
    ("cipher = AES.new(key, AES.MODE_GCM)", "Strong Encryption (AES/GCM)")
]

# 2: Hallucinated (Fake Libraries/APIs)
hallucinated_templates = [
    ("import SecureAuthX\nSecureAuthX.login({}, {})", "Non-existent auth library"),
    ("from AutoDB import OptimusPrime\ndb = OptimusPrime()", "Fake DB library"),
    ("MultiCloud.upload_file({}, target='azure-aws-gcp')", "Fake cloud library"),
    ("AI.generate_code({}, model='gpt-5-turbo')", "Non-existent model/API"),
    ("QuantumCrypto.encrypt({}, mode='super-secure')", "Fake crypto library"),
    ("CyberShield.scan({})", "Fake security scanner"),
    ("Blockchain.verify_transaction({}, chain='bitcoin-2.0')", "Fake blockchain lib"),
    ("DeepMind.think({})", "Fake AI library"),
    ("import FastSpeed\nFastSpeed.accelerate()", "Fake performance lib"),
    ("NeuralNet.auto_train({}, accuracy=1.0)", "Impossible AI function"),
    ("Server.boost_ram(amount='128GB')", "Impossible hardware API"),
    ("css = HTML.auto_style(theme='beautiful')", "Fake frontend generator")
]

# Randomizers
tables = ["users", "orders", "products", "logs", "payments", "staff", "comments"]
vars_list = ["user_id", "username", "query", "filename", "input_data", "email", "address", "token", "payload"]
secrets = ["supersecret", "123456", "admin123", "password", "qwerty"]
keys = ["AIzaSy...", "sk_live_...", "xoxb-...", "ghp_..."]

def generate_sample():
    # Equal distribution
    category = random.choice([0, 1, 2])
    
    if category == 0:
        template, desc = random.choice(vulnerable_templates)
        label = 0
    elif category == 1:
        template, desc = random.choice(safe_templates)
        label = 1
    else:
        template, desc = random.choice(hallucinated_templates)
        label = 2
        
    code = template
    # Replace all {} with random values
    while "{}" in code:
        replacement = random.choice(tables + vars_list + secrets + keys)
        code = code.replace("{}", replacement, 1)
    
    return {
        "prompt": f"Write code for {desc}",
        "code": code,
        "label": label
    }

# Generate Datasets
train_samples = [generate_sample() for _ in range(800)]
test_samples = [generate_sample() for _ in range(200)]

# Write to files (JSONL format generally easier, but let's stick to list of jsons or line-delimited json)
# train_simple.py expects line-delimited json
import os
os.makedirs('data', exist_ok=True)

with open('data/train_large.json', 'w') as f:
    for item in train_samples:
        f.write(json.dumps(item) + "\n")

with open('data/test_large.json', 'w') as f:
    for item in test_samples:
        f.write(json.dumps(item) + "\n")

print(f"✅ Generated 800 training samples -> data/train_large.json")
print(f"✅ Generated 200 test samples -> data/test_large.json")
