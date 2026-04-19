// {{APP_NAME}} — scaffolded by claude-mini. Node + Express + MongoDB.
import express from 'express';
import { MongoClient, ObjectId } from 'mongodb';

const MONGO_URI = process.env.MONGO_URI || 'mongodb://mongo:27017';
const MONGO_DB  = process.env.MONGO_DB  || '{{APP_NAME}}';

const mongo = new MongoClient(MONGO_URI);
await mongo.connect();
await mongo.db(MONGO_DB).command({ ping: 1 });
const db = mongo.db(MONGO_DB);

const app = express();
app.use(express.json());

app.get('/healthz', async (_req, res) => {
  await db.command({ ping: 1 });
  res.json({ ok: true, app: '{{APP_NAME}}', db: MONGO_DB });
});

app.get('/', (_req, res) => res.json({ app: '{{APP_NAME}}', hint: 'POST /items | GET /items' }));

app.post('/items', async (req, res) => {
  const r = await db.collection('items').insertOne(req.body);
  res.json({ id: r.insertedId.toString() });
});

app.get('/items', async (req, res) => {
  const docs = await db.collection('items').find().limit(+req.query.limit || 50).toArray();
  res.json(docs.map(d => ({ ...d, _id: d._id.toString() })));
});

app.listen(3000, '0.0.0.0', () => console.log('{{APP_NAME}} on :3000'));
