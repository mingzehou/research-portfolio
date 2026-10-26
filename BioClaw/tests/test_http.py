import json
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from services.api.server import Application,handler_for


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(Application(cls.temp.name)))
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.url=f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join();cls.temp.cleanup()

    def test_health(self):
        with urllib.request.urlopen(self.url+'/api/health') as response:
            self.assertEqual(json.load(response)['status'],'ok')

    def test_remote_origin_and_rebinding_host_rejected(self):
        for headers in ({'Origin':'https://example.com'},{'Host':'example.com'}):
            request=urllib.request.Request(self.url+'/api/health',headers=headers)
            with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
            self.assertEqual(error.exception.code,403)

    def test_post_requires_json(self):
        request=urllib.request.Request(self.url+'/api/sessions',data=b'title=bad')
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        self.assertEqual(error.exception.code,415)

    def test_invalid_json_is_400(self):
        request=urllib.request.Request(self.url+'/api/sessions',data=b'{bad',headers={'Content-Type':'application/json'})
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        self.assertEqual(error.exception.code,400)

    def test_missing_route_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(self.url+'/api/absent')
        self.assertEqual(error.exception.code,404)


if __name__=='__main__':unittest.main()
